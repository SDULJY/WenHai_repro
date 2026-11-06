"""QC the downloaded truth and compare the 2019-01-01 field with the official IC."""
import argparse
import csv
import json
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import config
import ocean_eval as oe

HARD_THRESHOLDS = {"thetao": 1.0, "zos": 0.1}
SOFT_THRESHOLDS = {"thetao": 0.1, "so": 0.1, "uo": 0.05, "vo": 0.05, "zos": 0.02}
UNITS_EXPECTED = {"thetao": "degrees_C", "so": "1e-3", "uo": "m s-1", "vo": "m s-1", "zos": "m"}


def value_ranges_ok(var, values):
    v = values[np.isfinite(values)]
    if v.size == 0:
        return False, "no finite values"
    med = float(np.median(v))
    if var == "thetao" and not (-5.0 < med < 40.0):
        return False, f"thetao median {med:.3f} (Kelvin?)"
    if var == "so" and not (0.0 < med < 60.0):
        return False, f"so median {med:.3f}"
    if var in ("uo", "vo") and abs(med) > 5.0:
        return False, f"{var} median {med:.3f}"
    if var == "zos" and abs(med) > 10.0:
        return False, f"zos median {med:.3f} (mm?)"
    return True, "ok"


def jsonable(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return np.nan
    aa = a - a.mean()
    bb = b - b.mean()
    den = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    return float((aa * bb).sum() / den) if den > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2019-01-01")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--sample", default=str(config.INIT_PATH))
    args = ap.parse_args()
    d = date.fromisoformat(args.date)
    raw_path = args.raw or str(config.raw_path(d))

    sample_depth, sample_lat, sample_lon = oe.load_sample_grid()
    with xr.open_dataset(args.sample) as sds:
        sample_vars = {v: sds[v].isel(time=0).values for v in config.VARS}

    with xr.open_dataset(raw_path) as raw:
        try:
            raw_coords = oe.coordinate_report(raw)
        except Exception as exc:  # noqa: BLE001 - report raw-axis variations
            raw_coords = {"error": str(exc)}
        raw_report = {
            "path": raw_path,
            "bytes": int(__import__("os").path.getsize(raw_path)),
            "dims": {k: int(v) for k, v in raw.sizes.items()},
            "coords": raw_coords,
            "time": oe.time_report(raw),
            "attrs": {k: str(v) for k, v in raw.attrs.items()},
            "variables": {},
        }
        for v in config.VARS:
            if v in raw:
                raw_report["variables"][v] = {
                    "dims": list(raw[v].dims),
                    "shape": list(raw[v].shape),
                    "dtype": str(raw[v].dtype),
                    "units": jsonable(raw[v].attrs.get("units")),
                    "cell_methods": jsonable(raw[v].attrs.get("cell_methods")),
                    "_FillValue": jsonable(raw[v].encoding.get("_FillValue")),
                    "scale_factor": jsonable(raw[v].encoding.get("scale_factor")),
                    "add_offset": jsonable(raw[v].encoding.get("add_offset")),
                }

        norm = oe.normalize_coordinates(raw, sample_depth, sample_lat, sample_lon)
        norm_report = {
            "coords": oe.coordinate_report(norm),
            "time": oe.time_report(norm),
            "depth_match_max_m": float(norm.attrs["whao_depth_match_max_m"]),
            "lat_match_max_deg": float(norm.attrs["whao_lat_match_max_deg"]),
            "lon_match_max_deg": float(norm.attrs["whao_lon_match_max_deg"]),
            "vars": {},
        }

        rows = []
        summary = {}
        fig_data = {}
        hard_fail = []
        warnings = []
        for var in config.VARS:
            truth_da = norm[var].isel(time=0)
            truth = truth_da.values
            samp = sample_vars[var]
            if truth.shape != samp.shape:
                hard_fail.append(f"{var}: shape truth {truth.shape} != sample {samp.shape}")
                continue
            units = norm[var].attrs.get("units")
            norm_report["vars"][var] = {"shape": list(truth.shape),
                                        "units": str(units) if units is not None else None,
                                        "dtype": str(truth.dtype)}
            if units and units.replace(" ", "") != UNITS_EXPECTED[var].replace(" ", ""):
                warnings.append(
                    f"{var}: units attr {units!r} differs from expected "
                    f"{UNITS_EXPECTED[var]!r}; check before scaling"
                )
            ok, msg = value_ranges_ok(var, truth)
            if not ok:
                hard_fail.append(f"{var}: range check: {msg}")

            levels = range(truth.shape[0]) if truth.ndim == 3 else [None]
            ratios = []
            for k in levels:
                if k is None:
                    t = truth
                    s = samp
                    depth_m = float("nan")
                    ki = 0
                    if var == "zos":
                        fig_data["zos"] = t - s
                else:
                    t = truth[k]
                    s = samp[k]
                    depth_m = float(sample_depth[k])
                    ki = k
                    if var == "thetao" and k == 0:
                        fig_data["thetao_surface"] = t - s
                    if var == "so" and k == 0:
                        fig_data["so_surface"] = t - s
                finite_s = np.isfinite(s)
                finite_t = np.isfinite(t)
                valid = finite_s & finite_t
                ns, nt, nv = int(finite_s.sum()), int(finite_t.sum()), int(valid.sum())
                if nv == 0:
                    hard_fail.append(f"{var} level {ki}: no overlapping finite values")
                    continue
                diff = (t[valid].astype(np.float64) - s[valid].astype(np.float64))
                rmse = float(np.sqrt(np.mean(diff ** 2)))
                bias = float(np.mean(diff))
                mae = float(np.mean(np.abs(diff)))
                max_abs = float(np.max(np.abs(diff)))
                p999 = float(np.percentile(np.abs(diff), 99.9))
                corr = pearson(t[valid], s[valid])
                union = int((finite_s | finite_t).sum())
                jaccard = float(nv / union) if union else np.nan
                rows.append({
                    "variable": var, "level_index": ki, "depth_m": depth_m,
                    "n_valid": nv, "n_sample_finite": ns, "n_truth_finite": nt,
                    "n_sample_only": int((finite_s & ~finite_t).sum()),
                    "n_truth_only": int((finite_t & ~finite_s).sum()),
                    "jaccard": jaccard,
                    "bias_truth_minus_sample": bias, "rmse": rmse, "mae": mae,
                    "max_abs": max_abs, "p99_9_abs": p999, "corr": corr,
                    "sample_mean": float(np.mean(s[valid])),
                    "truth_mean": float(np.mean(t[valid])),
                })
                ratios.append((nv, rmse))

            if ratios:
                total_n = sum(n for n, _ in ratios)
                rmse3 = float(np.sqrt(sum(n * r * r for n, r in ratios) / total_n))
                summary[var] = {
                    "n_levels": len(ratios),
                    "n_valid": total_n,
                    "rmse_aggregate_simple": rmse3,
                    "units": str(units) if units is not None else None,
                }
                limit = HARD_THRESHOLDS.get(var)
                if limit is not None and rmse3 > limit:
                    hard_fail.append(f"{var}: aggregate RMSE {rmse3:.4g} > hard limit {limit}")
                soft = SOFT_THRESHOLDS.get(var)
                if soft is not None and rmse3 > soft:
                    warnings.append(f"{var}: aggregate RMSE {rmse3:.4g} > soft limit {soft}")

    status = "fail" if hard_fail else ("warn" if warnings else "pass")
    result = {
        "date": d.isoformat(),
        "status": status,
        "hard_failures": hard_fail,
        "warnings": warnings,
        "summary": summary,
        "raw": raw_report,
        "normalized": norm_report,
    }
    config.TRUTH_QC_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TRUTH_QC_DIR / f"qc_truth_{d.isoformat()}.json", "w") as f:
        json.dump(result, f, indent=2)
    with open(config.OUT_DIR / "qc_coordinates.json", "w") as f:
        json.dump({"date": d.isoformat(), "raw": raw_report, "normalized": norm_report,
                   "time_alignment": {
                       "sample_label": "2019-01-01T12:00:00",
                       "truth_label": norm_report["time"]["values"][0],
                       "alignment": "calendar date; no timestamp shift"}}, f, indent=2)

    with open(config.OUT_DIR / "qc_initial.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # QC figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="#fcfcfb")
    for ax, key, title in zip(
        axes.ravel()[:3],
        ["thetao_surface", "so_surface", "zos"],
        ["(a) thetao surface: truth - sample", "(b) so surface: truth - sample",
         "(c) zos: truth - sample"],
    ):
        field = fig_data.get(key)
        if field is None:
            ax.axis("off")
            continue
        lim = np.nanpercentile(np.abs(field), 99.5)
        lim = max(lim, 1e-6)
        im = ax.pcolormesh(sample_lon[::4], sample_lat[::4], field[::4, ::4],
                           cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto",
                           rasterized=True)
        ax.set_facecolor("#e1e0d9")
        ax.set_title(title, loc="left", fontsize=11)
        fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.03, fraction=0.05)
    ax = axes.ravel()[3]
    theta_profile = [r for r in rows if r["variable"] == "thetao"]
    so_profile = [r for r in rows if r["variable"] == "so"]
    ax.plot([r["rmse"] for r in theta_profile], [r["depth_m"] for r in theta_profile],
            "o-", label="thetao", color="#2a78d6")
    ax.plot([r["rmse"] for r in so_profile], [r["depth_m"] for r in so_profile],
            "s-", label="so", color="#eb6834")
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (truth - sample)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("(d) profile of IC/reference difference", loc="left", fontsize=11)
    ax.legend()
    fig.suptitle(f"GLORYS truth vs official IC, {d.isoformat()}", fontsize=13, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(config.TRUTH_QC_DIR / "qc_ic_diff.png", dpi=150)
    plt.close(fig)

    print(json.dumps({"status": status, "hard_failures": hard_fail,
                      "warnings": warnings, "summary": summary}, indent=2))
    if hard_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Compute WenHai and persistence errors against GLORYS truth, by lead/variable/depth."""
import argparse
import csv
import json
import time
from datetime import date

import numpy as np
import xarray as xr

import config
import ocean_eval as oe

LEVEL_COLUMNS = [
    "lead", "valid_date", "variable", "units", "level_index", "depth_m",
    "n_expected", "n_valid", "n_model_nonfinite", "weight_sum", "area_km2",
    "model_rmse_area", "model_bias_area", "model_mae_area", "model_nrmse_area",
    "model_rmse_simple", "model_bias_simple", "model_mae_simple",
    "persist_rmse_area", "persist_bias_area", "persist_mae_area", "persist_nrmse_area",
    "persist_rmse_simple", "persist_bias_simple", "persist_mae_simple",
    "pss_area", "pss_simple", "truth_std_area", "is_initial_reference",
]
SUMMARY_COLUMNS = [
    "lead", "valid_date", "variable", "units", "n_levels",
    "n_expected_total", "n_valid_total", "n_model_nonfinite_total",
    "truth_nonfinite_in_support_total", "init_nonfinite_in_support_total",
    "weight_sum", "area_km2",
    "model_rmse_area", "model_bias_area", "model_mae_area", "model_nrmse_area",
    "model_rmse_simple", "model_bias_simple",
    "persist_rmse_area", "persist_bias_area", "persist_mae_area", "persist_nrmse_area",
    "persist_rmse_simple", "persist_bias_simple",
    "pss_area", "pss_simple", "truth_std_area", "is_initial_reference",
]
COVERAGE_COLUMNS = [
    "lead", "valid_date", "variable", "level_index", "depth_m",
    "n_expected", "n_valid", "n_model_nonfinite",
    "truth_nonfinite_in_support", "init_nonfinite_in_support",
    "weight_sum", "area_km2",
]
RANGE_COLUMNS = [
    "lead", "valid_date", "variable", "level_index", "depth_m",
    "n_expected", "n_valid", "n_outside", "frac_outside",
    "rmse_all", "rmse_inside", "rmse_outside", "bias_inside", "bias_outside",
    "model_norm_min", "model_norm_max",
]


def parse_leads(text):
    if text == "all":
        return config.LEADS
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def level_row(lead, d, var, units, k, depth_m, n_expected, n_valid,
              n_model_nonfinite, model_m, persist_m, model_s, persist_s,
              range_m, is_initial):
    row = {
        "lead": lead, "valid_date": d, "variable": var, "units": units,
        "level_index": k, "depth_m": depth_m,
        "n_expected": n_expected, "n_valid": n_valid,
        "n_model_nonfinite": n_model_nonfinite,
        "weight_sum": model_m["weight_sum"], "area_km2": model_m["area_km2"],
        "is_initial_reference": int(is_initial),
    }
    for prefix, m in (("model", model_m), ("persist", persist_m)):
        for key in ("rmse_area", "bias_area", "mae_area", "nrmse_area",
                    "rmse_simple", "bias_simple", "mae_simple"):
            row[f"{prefix}_{key}"] = m[key]
    row["truth_std_area"] = model_m["truth_std_area"]
    row["pss_area"] = (np.nan if is_initial else
                       oe.skill_score(model_m["rmse_area"], persist_m["rmse_area"]))
    row["pss_simple"] = (np.nan if is_initial else
                         oe.skill_score(model_m["rmse_simple"], persist_m["rmse_simple"]))
    row.update(range_m)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", default="all")
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    leads = parse_leads(args.leads)
    out_dir = __import__("pathlib").Path(args.out_dir)
    result_dir = out_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    depth, lat, lon = oe.load_sample_grid()
    mask = oe.load_mask()
    min_g, max_g = oe.load_norm_ranges()
    coslat = oe.cos_lat_weights(lat)
    row_area = oe.row_area_km2(lat)

    t0 = time.time()
    with xr.open_dataset(config.INIT_PATH) as sds:
        init = {v: sds[v].isel(time=0).values.astype(np.float32) for v in config.VARS}
    print(f"loaded init {time.time()-t0:.1f}s", flush=True)

    level_rows, summary_rows, coverage_rows, range_rows = [], [], [], []
    maps = {}
    total_model_nonfinite = 0

    for lead in leads:
        d = config.date_for_lead(lead).isoformat()
        truth_path = config.canonical_path(config.date_for_lead(lead))
        t_lead = time.time()
        for var in config.VARS:
            units = config.UNITS[var]
            if lead == 0:
                model_arr = init[var]
            else:
                with xr.open_dataset(config.model_path(lead)) as mds:
                    model_arr = mds[var].isel(time=0).values
            with xr.open_dataset(truth_path) as tds:
                truth_arr = tds[var].isel(time=0).values
            init_arr = init[var]
            nlev = 1 if var == "zos" else truth_arr.shape[0]
            agg_model = oe.empty_sums()
            agg_persist = oe.empty_sums()
            n_expected_total = n_valid_total = n_model_nonfinite_total = 0
            truth_nf_total = init_nf_total = 0

            for k in range(nlev):
                ch = config.channel(var, k)
                if var == "zos":
                    m2 = model_arr
                    t2 = truth_arr
                    i2 = init_arr
                    depth_m = float("nan")
                else:
                    m2 = model_arr[k]
                    t2 = truth_arr[k]
                    i2 = init_arr[k]
                    depth_m = float(depth[k])

                support = mask[ch]
                truth_finite = np.isfinite(t2)
                init_finite = np.isfinite(i2)
                model_finite = np.isfinite(m2)
                truth_nf = support & ~truth_finite
                init_nf = support & ~init_finite
                expected = support & truth_finite & init_finite
                valid = expected & model_finite
                model_nonfinite = expected & ~model_finite

                n_exp = int(expected.sum())
                n_val = int(valid.sum())
                n_mnf = int(model_nonfinite.sum())
                total_model_nonfinite += n_mnf
                n_expected_total += n_exp
                n_valid_total += n_val
                n_model_nonfinite_total += n_mnf
                truth_nf_total += int(truth_nf.sum())
                init_nf_total += int(init_nf.sum())

                norm_min = float(min_g[ch])
                norm_max = float(max_g[ch])
                sm = oe.masked_sums(m2, t2, valid, coslat, row_area=row_area,
                                    norm_min=norm_min, norm_max=norm_max)
                sp = oe.masked_sums(i2, t2, valid, coslat, row_area=row_area)
                mm = oe.sums_to_metrics(sm)
                pm = oe.sums_to_metrics(sp)
                rm = oe.range_metrics(sm)
                oe.add_sums(agg_model, sm)
                oe.add_sums(agg_persist, sp)

                level_rows.append(level_row(
                    lead, d, var, units, k, depth_m, n_exp, n_val, n_mnf,
                    mm, pm, sm, sp, rm, lead == 0))
                coverage_rows.append({
                    "lead": lead, "valid_date": d, "variable": var,
                    "level_index": k, "depth_m": depth_m,
                    "n_expected": n_exp, "n_valid": n_val,
                    "n_model_nonfinite": n_mnf,
                    "truth_nonfinite_in_support": int(truth_nf.sum()),
                    "init_nonfinite_in_support": int(init_nf.sum()),
                    "weight_sum": mm["weight_sum"], "area_km2": mm["area_km2"],
                })
                range_rows.append({
                    "lead": lead, "valid_date": d, "variable": var,
                    "level_index": k, "depth_m": depth_m,
                    "n_expected": n_exp, "n_valid": n_val,
                    "model_norm_min": norm_min, "model_norm_max": norm_max,
                    **rm,
                })

                if lead == 10 and var == "thetao" and k in (0, 12):
                    maps[f"thetao_{'surface' if k == 0 else '109m'}_diff"] = (
                        m2.astype(np.float32) - t2.astype(np.float32))
                if lead == 10 and var in ("so", "uo", "vo") and k == 0:
                    maps[f"{var}_surface_diff"] = m2.astype(np.float32) - t2.astype(np.float32)
                if lead == 10 and var == "zos":
                    maps["zos_diff"] = m2.astype(np.float32) - t2.astype(np.float32)

            mm3 = oe.sums_to_metrics(agg_model)
            pm3 = oe.sums_to_metrics(agg_persist)
            summary_rows.append({
                "lead": lead, "valid_date": d, "variable": var, "units": units,
                "n_levels": nlev,
                "n_expected_total": n_expected_total,
                "n_valid_total": n_valid_total,
                "n_model_nonfinite_total": n_model_nonfinite_total,
                "truth_nonfinite_in_support_total": truth_nf_total,
                "init_nonfinite_in_support_total": init_nf_total,
                "weight_sum": mm3["weight_sum"], "area_km2": mm3["area_km2"],
                "model_rmse_area": mm3["rmse_area"],
                "model_bias_area": mm3["bias_area"],
                "model_mae_area": mm3["mae_area"],
                "model_nrmse_area": mm3["nrmse_area"],
                "model_rmse_simple": mm3["rmse_simple"],
                "model_bias_simple": mm3["bias_simple"],
                "persist_rmse_area": pm3["rmse_area"],
                "persist_bias_area": pm3["bias_area"],
                "persist_mae_area": pm3["mae_area"],
                "persist_nrmse_area": pm3["nrmse_area"],
                "persist_rmse_simple": pm3["rmse_simple"],
                "persist_bias_simple": pm3["bias_simple"],
                "pss_area": (np.nan if lead == 0 else
                             oe.skill_score(mm3["rmse_area"], pm3["rmse_area"])),
                "pss_simple": (np.nan if lead == 0 else
                               oe.skill_score(mm3["rmse_simple"], pm3["rmse_simple"])),
                "truth_std_area": mm3["truth_std_area"],
                "is_initial_reference": int(lead == 0),
            })
            print(f"lead {lead:2d} {d} {var:6s} n_valid={n_valid_total:9d} "
                  f"rmse={mm3['rmse_area']:.5g} persist={pm3['rmse_area']:.5g} "
                  f"({time.time()-t_lead:.1f}s)", flush=True)
            del model_arr, truth_arr

        print(f"lead {lead} done in {time.time()-t_lead:.1f}s", flush=True)

    if maps:
        ds = xr.Dataset(
            {k: (("latitude", "longitude"), v) for k, v in maps.items()},
            coords={"latitude": lat.astype(np.float32),
                    "longitude": lon.astype(np.float32)},
        )
        ds.attrs["description"] = "WenHai minus GLORYS, lead 10, for error maps"
        ds.to_netcdf(result_dir / "maps_lead10_diff.nc", encoding={
            k: {"zlib": True, "complevel": 4} for k in maps})
        ds.close()

    write_csv(result_dir / "metrics_by_lead_var_depth.csv", LEVEL_COLUMNS, level_rows)
    write_csv(result_dir / "summary_by_lead.csv", SUMMARY_COLUMNS, summary_rows)
    write_csv(result_dir / "coverage.csv", COVERAGE_COLUMNS, coverage_rows)
    write_csv(result_dir / "range_diagnostics.csv", RANGE_COLUMNS, range_rows)

    # Self-check: independent recomputation of lead 10, thetao surface.
    self_check = {"performed": False}
    if args.self_check and 10 in leads:
        m = xr.open_dataset(config.model_path(10)).thetao.isel(time=0, depth=0).values
        t = xr.open_dataset(config.canonical_path(config.date_for_lead(10))).thetao.isel(time=0, depth=0).values
        i = init["thetao"][0]
        valid = mask[46] & np.isfinite(m) & np.isfinite(t) & np.isfinite(i)
        w = coslat[:, None] * valid
        e = np.zeros_like(m, dtype=np.float64)
        np.subtract(m, t, out=e, where=valid)
        rmse = float(np.sqrt((w * e * e).sum() / w.sum()))
        row = next(r for r in level_rows
                   if r["lead"] == 10 and r["variable"] == "thetao" and r["level_index"] == 0)
        rel = abs(rmse - row["model_rmse_area"]) / max(abs(row["model_rmse_area"]), 1e-12)
        self_check = {"performed": True, "independent_rmse": rmse,
                      "csv_rmse": row["model_rmse_area"], "relative_diff": rel,
                      "passed": bool(rel < 1e-6)}
        print("self-check", self_check, flush=True)

    qc = {
        "leads": leads,
        "n_level_rows": len(level_rows),
        "n_summary_rows": len(summary_rows),
        "n_coverage_rows": len(coverage_rows),
        "n_range_rows": len(range_rows),
        "total_model_nonfinite": int(total_model_nonfinite),
        "all_expected_metrics_finite": bool(all(
            np.isfinite(r["model_rmse_area"]) and np.isfinite(r["persist_rmse_area"])
            for r in summary_rows)),
        "self_check": self_check,
    }
    with open(result_dir / "eval_qc.json", "w") as f:
        json.dump(qc, f, indent=2)
    with open(result_dir / "summary.json", "w") as f:
        json.dump({"qc": qc, "config": {
            "product": config.PRODUCT_ID, "dataset": config.DATASET_ID,
            "version": config.DATASET_VERSION, "weights": "cos(latitude)",
            "levels": 23, "dates": [config.date_for_lead(l).isoformat() for l in leads],
        }}, f, indent=2)
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()

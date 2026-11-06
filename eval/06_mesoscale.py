"""Mesoscale-intensity diagnostics in a fixed Kuroshio Extension box."""
import argparse
import csv
import json

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

import config
import ocean_eval as oe

REGION = (30.0, 50.0, 130.0, 160.0)  # lat_min, lat_max, lon_min, lon_max
PAD = (20.0, 60.0, 120.0, 170.0)


def crop_indices(lat, lon, bounds):
    la0, la1, lo0, lo1 = bounds
    ilat = np.where((lat >= la0) & (lat <= la1))[0]
    ilon = np.where((lon >= lo0) & (lon <= lo1))[0]
    return ilat, ilon


def smooth_anomaly(field, valid, size):
    filled = np.where(valid, field.astype(np.float64), 0.0)
    v = valid.astype(np.float64)
    sf = uniform_filter(filled, size=size, mode="nearest")
    sv = uniform_filter(v, size=size, mode="nearest")
    sm = np.full(field.shape, np.nan, dtype=np.float64)
    ok = sv > 0.25
    sm[ok] = sf[ok] / sv[ok]
    return field.astype(np.float64) - sm


def rms(a, valid):
    if not np.any(valid):
        return np.nan
    return float(np.sqrt(np.mean(a[valid] ** 2)))


def mean_field(a, valid):
    if not np.any(valid):
        return np.nan
    return float(np.mean(a[valid]))


def corr(a, b, valid):
    if valid.sum() < 2:
        return np.nan
    x = a[valid].astype(np.float64)
    y = b[valid].astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", default="1,5,10")
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    args = ap.parse_args()
    leads = [int(s) for s in args.leads.split(",")]
    out_dir = __import__("pathlib").Path(args.out_dir)
    result_dir = out_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    depth, lat, lon = oe.load_sample_grid()
    mask = oe.load_mask()
    ilat_pad, ilon_pad = crop_indices(lat, lon, PAD)
    ilat, ilon = crop_indices(lat, lon, REGION)
    lat_pad, lon_pad = lat[ilat_pad], lon[ilon_pad]
    ri = np.where((lat_pad >= REGION[0]) & (lat_pad <= REGION[1]))[0]
    rj = np.where((lon_pad >= REGION[2]) & (lon_pad <= REGION[3]))[0]
    lat_c, lon_c = lat_pad[ri], lon_pad[rj]
    dlat = abs(float(np.diff(lat).mean()))
    dlon = abs(float(np.diff(lon).mean()))
    size = (max(3, int(round(config.MESO_SMOOTH_DEG / dlat))),
            max(3, int(round(config.MESO_SMOOTH_DEG / dlon))))
    print("smoothing kernel", size, "cells", flush=True)

    with xr.open_dataset(config.INIT_PATH) as sds:
        init = {v: sds[v].isel(time=0).values.astype(np.float32) for v in config.VARS}

    def surface(ds, var):
        return ds[var].isel(time=0, depth=0).values if var != "zos" else ds[var].isel(time=0).values

    rows = []
    fields = {"latitude": lat_c.astype(np.float32),
              "longitude": lon_c.astype(np.float32)}

    for lead in leads:
        d = config.date_for_lead(lead)
        with xr.open_dataset(config.model_path(lead)) as mds, \
                xr.open_dataset(config.canonical_path(d)) as tds:
            ref = {v: surface(tds, v) for v in ("thetao", "so", "uo", "vo", "zos")}
            mod = {v: surface(mds, v) for v in ("thetao", "so", "uo", "vo", "zos")}
        per = {v: init[v][0] if init[v].ndim == 3 else init[v]
               for v in ("thetao", "so", "uo", "vo", "zos")}

        # Per-variable mask channels for the padded crop.
        def crop(field, ch):
            sub = field[np.ix_(ilat_pad, ilon_pad)].astype(np.float64)
            val = mask[ch][np.ix_(ilat_pad, ilon_pad)]
            val = val & np.isfinite(sub)
            anom = smooth_anomaly(sub, val, size)
            return sub, val, anom

        ch_thetao = 46
        ch_so = 69
        ch_uo = 0
        ch_vo = 23
        ch_zos = 92

        _, val_t_ref, anom_t_ref = crop(ref["thetao"], ch_thetao)
        _, val_t_mod, anom_t_mod = crop(mod["thetao"], ch_thetao)
        _, val_t_per, anom_t_per = crop(per["thetao"], ch_thetao)

        _, val_s_ref, anom_s_ref = crop(ref["zos"], ch_zos)
        _, val_s_mod, anom_s_mod = crop(mod["zos"], ch_zos)
        _, val_s_per, anom_s_per = crop(per["zos"], ch_zos)

        _, val_sal_ref, anom_sal_ref = crop(ref["so"], ch_so)
        _, val_sal_mod, anom_sal_mod = crop(mod["so"], ch_so)
        _, val_sal_per, anom_sal_per = crop(per["so"], ch_so)

        u_ref = crop(ref["uo"], ch_uo)[2]
        v_ref = crop(ref["vo"], ch_vo)[2]
        u_mod = crop(mod["uo"], ch_uo)[2]
        v_mod = crop(mod["vo"], ch_vo)[2]
        u_per = crop(per["uo"], ch_uo)[2]
        v_per = crop(per["vo"], ch_vo)[2]
        val_uv_ref = (np.isfinite(u_ref) & np.isfinite(v_ref))
        val_uv_mod = (np.isfinite(u_mod) & np.isfinite(v_mod))
        val_uv_per = (np.isfinite(u_per) & np.isfinite(v_per))
        eke_ref = 0.5 * (u_ref ** 2 + v_ref ** 2)
        eke_mod = 0.5 * (u_mod ** 2 + v_mod ** 2)
        eke_per = 0.5 * (u_per ** 2 + v_per ** 2)

        # Crop to the reporting region for statistics and plotting.
        def rc(a, pad_valid=None):
            aa = a[np.ix_(ri, rj)]
            if pad_valid is None:
                return aa
            return aa, pad_valid[np.ix_(ri, rj)]

        t_ref, vt_ref = rc(anom_t_ref, val_t_ref)
        t_mod, vt_mod = rc(anom_t_mod, val_t_mod)
        t_per, vt_per = rc(anom_t_per, val_t_per)
        s_ref, vs_ref = rc(anom_s_ref, val_s_ref)
        s_mod, vs_mod = rc(anom_s_mod, val_s_mod)
        s_per, vs_per = rc(anom_s_per, val_s_per)
        sal_ref, vsal_ref = rc(anom_sal_ref, val_sal_ref)
        sal_mod, vsal_mod = rc(anom_sal_mod, val_sal_mod)
        sal_per, vsal_per = rc(anom_sal_per, val_sal_per)
        e_ref, ve_ref = rc(eke_ref, val_uv_ref)
        e_mod, ve_mod = rc(eke_mod, val_uv_mod)
        e_per, ve_per = rc(eke_per, val_uv_per)

        t_err = rc(mod["thetao"][np.ix_(ilat_pad, ilon_pad)] -
                   ref["thetao"][np.ix_(ilat_pad, ilon_pad)])
        s_err = rc(mod["zos"][np.ix_(ilat_pad, ilon_pad)] -
                   ref["zos"][np.ix_(ilat_pad, ilon_pad)])
        sal_err = rc(mod["so"][np.ix_(ilat_pad, ilon_pad)] -
                     ref["so"][np.ix_(ilat_pad, ilon_pad)])

        # Common valid masks for fair ratios within each field.
        vt = (vt_ref & vt_mod & vt_per
              & np.isfinite(t_ref) & np.isfinite(t_mod) & np.isfinite(t_per))
        vs = (vs_ref & vs_mod & vs_per
              & np.isfinite(s_ref) & np.isfinite(s_mod) & np.isfinite(s_per))
        vsal = (vsal_ref & vsal_mod & vsal_per
                & np.isfinite(sal_ref) & np.isfinite(sal_mod) & np.isfinite(sal_per))
        ve = (ve_ref & ve_mod & ve_per
              & np.isfinite(e_ref) & np.isfinite(e_mod) & np.isfinite(e_per))

        rows.append({
            "lead": lead, "valid_date": d.isoformat(),
            "region": "Kuroshio Extension 30-50N 130-160E",
            "variable": "sst_anomaly", "metric": "rms_anomaly",
            "ref_intensity": rms(t_ref, vt), "model_intensity": rms(t_mod, vt),
            "persist_intensity": rms(t_per, vt),
            "model_ratio": rms(t_mod, vt) / rms(t_ref, vt) if rms(t_ref, vt) else np.nan,
            "persist_ratio": rms(t_per, vt) / rms(t_ref, vt) if rms(t_ref, vt) else np.nan,
            "pattern_corr": corr(t_mod, t_ref, vt),
            "n_cells": int(vt.sum()),
        })
        rows.append({
            "lead": lead, "valid_date": d.isoformat(),
            "region": "Kuroshio Extension 30-50N 130-160E",
            "variable": "ssh_anomaly", "metric": "rms_anomaly",
            "ref_intensity": rms(s_ref, vs), "model_intensity": rms(s_mod, vs),
            "persist_intensity": rms(s_per, vs),
            "model_ratio": rms(s_mod, vs) / rms(s_ref, vs) if rms(s_ref, vs) else np.nan,
            "persist_ratio": rms(s_per, vs) / rms(s_ref, vs) if rms(s_ref, vs) else np.nan,
            "pattern_corr": corr(s_mod, s_ref, vs),
            "n_cells": int(vs.sum()),
        })
        rows.append({
            "lead": lead, "valid_date": d.isoformat(),
            "region": "Kuroshio Extension 30-50N 130-160E",
            "variable": "sss_anomaly", "metric": "rms_anomaly",
            "ref_intensity": rms(sal_ref, vsal),
            "model_intensity": rms(sal_mod, vsal),
            "persist_intensity": rms(sal_per, vsal),
            "model_ratio": rms(sal_mod, vsal) / rms(sal_ref, vsal)
            if rms(sal_ref, vsal) else np.nan,
            "persist_ratio": rms(sal_per, vsal) / rms(sal_ref, vsal)
            if rms(sal_ref, vsal) else np.nan,
            "pattern_corr": corr(sal_mod, sal_ref, vsal),
            "n_cells": int(vsal.sum()),
        })
        rows.append({
            "lead": lead, "valid_date": d.isoformat(),
            "region": "Kuroshio Extension 30-50N 130-160E",
            "variable": "eke", "metric": "mean_eke",
            "ref_intensity": mean_field(e_ref, ve), "model_intensity": mean_field(e_mod, ve),
            "persist_intensity": mean_field(e_per, ve),
            "model_ratio": mean_field(e_mod, ve) / mean_field(e_ref, ve)
            if mean_field(e_ref, ve) else np.nan,
            "persist_ratio": mean_field(e_per, ve) / mean_field(e_ref, ve)
            if mean_field(e_ref, ve) else np.nan,
            "pattern_corr": corr(e_mod, e_ref, ve),
            "n_cells": int(ve.sum()),
        })

        prefix = f"lead{lead}_"
        for name, arr in (
            ("sst_anom_ref", t_ref), ("sst_anom_model", t_mod), ("sst_anom_persist", t_per),
            ("ssh_anom_ref", s_ref), ("ssh_anom_model", s_mod), ("ssh_anom_persist", s_per),
            ("sss_anom_ref", sal_ref), ("sss_anom_model", sal_mod),
            ("sss_anom_persist", sal_per),
            ("eke_ref", e_ref), ("eke_model", e_mod), ("eke_persist", e_per),
            ("sst_error", t_err), ("ssh_error", s_err), ("sss_error", sal_err),
        ):
            fields[prefix + name] = arr.astype(np.float32)
        print(f"lead {lead} mesoscale done", flush=True)

    with open(result_dir / "mesoscale_diagnostics.csv", "w", newline="") as f:
        cols = ["lead", "valid_date", "region", "variable", "metric",
                "ref_intensity", "model_intensity", "persist_intensity",
                "model_ratio", "persist_ratio", "pattern_corr", "n_cells"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(result_dir / "mesoscale_fields.npz", **fields)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

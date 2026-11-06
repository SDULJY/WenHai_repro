"""Canonicalize raw GLORYS daily files to the sample 23-level grid."""
import argparse
import hashlib
import json
from datetime import date

import numpy as np
import xarray as xr

import config
import ocean_eval as oe


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canon_one(d, sample_depth, sample_lat, sample_lon):
    raw_path = config.raw_path(d)
    out_path = config.canonical_path(d)
    with xr.open_dataset(raw_path) as raw:
        norm = oe.normalize_coordinates(raw, sample_depth, sample_lat, sample_lon)
        t = np.datetime64(d.isoformat(), "ns")
        data_vars = {}
        for v in config.VARS:
            da = norm[v].isel(time=0).astype(np.float32)
            da = da.where(np.isfinite(da))
            da = da.expand_dims(time=[t])
            coords = {
                "latitude": sample_lat.astype(np.float32),
                "longitude": sample_lon.astype(np.float32),
            }
            if v != "zos":
                coords["depth"] = sample_depth.astype(np.float32)
            da = da.assign_coords(**coords)
            da.attrs = dict(norm[v].attrs)
            da.attrs.update({
                "source_product": config.PRODUCT_ID,
                "source_dataset": config.DATASET_ID,
                "source_version": config.DATASET_VERSION,
                "original_time_label": str(norm.time.values[0]),
            })
            da.name = v
            data_vars[v] = da

        ds = xr.Dataset(data_vars)
        ds.attrs = {
            "title": "GLORYS12V1 daily mean, canonicalized for WenHai evaluation",
            "source": "Copernicus Marine GLOBAL_MULTIYEAR_PHY_001_030",
            "dataset_id": config.DATASET_ID,
            "dataset_version": config.DATASET_VERSION,
            "date": d.isoformat(),
            "time_alignment": "calendar date; original label recorded per variable",
        }
        encoding = {v: {"zlib": True, "complevel": 4, "shuffle": True}
                    for v in config.VARS}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(out_path, encoding=encoding)
        ds.close()

    # Verification of the written file.
    with xr.open_dataset(out_path) as chk:
        report = {
            "date": d.isoformat(),
            "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "sha256": sha256(out_path),
            "sizes": {k: int(v) for k, v in chk.sizes.items()},
            "time": [str(v) for v in chk.time.values],
            "depth_equal_sample": bool(np.array_equal(chk.depth.values, sample_depth.astype(np.float32))),
            "lat_equal_sample": bool(np.array_equal(chk.latitude.values, sample_lat.astype(np.float32))),
            "lon_equal_sample": bool(np.array_equal(chk.longitude.values, sample_lon.astype(np.float32))),
            "vars": {},
        }
        for v in config.VARS:
            arr = chk[v].values
            finite = np.isfinite(arr)
            report["vars"][v] = {
                "shape": list(arr.shape),
                "finite_cells": int(finite.sum()),
                "total_cells": int(arr.size),
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)),
            }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="all")
    args = ap.parse_args()
    if args.dates == "all":
        dates = config.TRUTH_DATES
    else:
        dates = [date.fromisoformat(s.strip()) for s in args.dates.split(",")]

    sample_depth, sample_lat, sample_lon = oe.load_sample_grid()
    config.CANON_DIR.mkdir(parents=True, exist_ok=True)
    config.TRUTH_QC_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for d in dates:
        print("canonicalizing", d)
        reports.append(canon_one(d, sample_depth, sample_lat, sample_lon))

    with open(config.TRUTH_QC_DIR / "canonical_qc.json", "w") as f:
        json.dump(reports, f, indent=2)
    with open(config.CANON_DIR / "SHA256SUMS", "w") as f:
        for r in reports:
            f.write(f"{r['sha256']}  {r['path'].split('/')[-1]}\n")
    print(json.dumps([{k: r[k] for k in ("date", "bytes", "sizes", "depth_equal_sample")}
                      for r in reports], indent=2))


if __name__ == "__main__":
    main()

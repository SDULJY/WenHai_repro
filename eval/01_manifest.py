"""Build manifest.json with data provenance, checksums, environment and forcing source."""
import hashlib
import json
import platform
import sys
from datetime import datetime

import numpy as np
import xarray as xr

import config

SCRIPT_DIR = config.WORK


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha_file(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def main():
    manifest = {"created": datetime.now().isoformat(), "experiment": {
        "init_date": config.INIT_DATE.isoformat(),
        "forecast_dates": [d.isoformat() for d in config.EVAL_DATES],
        "leads": config.LEADS,
        "variables": list(config.VARS),
        "levels": config.NLEVELS,
        "baseline": "persistence = 2019-01-01 official initial condition",
    }}

    # Data source / version
    desc_path = SCRIPT_DIR / "logs" / "describe_dataset.json"
    source = {
        "product_id": config.PRODUCT_ID,
        "dataset_id": config.DATASET_ID,
        "version": config.DATASET_VERSION,
        "doi": "10.48670/moi-00021",
        "service": "Copernicus Marine Data Store subset (original-files)",
        "request": {
            "variables": list(config.VARS),
            "longitude": [-180, 180],
            "latitude": [-80, 90],
            "depth": [0, 650],
            "dates": [d.isoformat() for d in config.TRUTH_DATES],
            "coordinates_selection_method": "inside",
        },
    }
    if desc_path.exists():
        d = json.load(open(desc_path))
        source["describe_checked"] = True
        source["describe_product_title"] = d["products"][0].get("title")
    manifest["data_source"] = source

    dl_path = SCRIPT_DIR / "logs" / "download_manifest.jsonl"
    downloads = []
    if dl_path.exists():
        for line in dl_path.read_text().splitlines():
            line = line.strip()
            if line:
                downloads.append(json.loads(line))
    manifest["downloads"] = downloads
    manifest["download_complete"] = len({d["date"] for d in downloads}) == len(config.TRUTH_DATES)

    # Official inputs and forecasts
    official = parse_sha_file(config.PROJECT / "setup" / "SHA256SUMS")
    manifest["official_files_sha256"] = official
    manifest["forecast_files_sha256"] = parse_sha_file(
        config.PROJECT / "setup" / "step3_10day" / "SHA256SUMS")

    # Truth files
    raw = {p.name: sha256(p) for p in sorted(config.RAW_DIR.glob("*.nc"))}
    canon = {p.name: sha256(p) for p in sorted(config.CANON_DIR.glob("*.nc"))}
    manifest["truth_raw_sha256"] = raw
    manifest["truth_canonical_sha256"] = canon
    manifest["truth_raw_files"] = len(raw)
    manifest["truth_canonical_files"] = len(canon)

    # Environment
    import xarray
    import netCDF4
    manifest["environment"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "xarray": xarray.__version__,
        "netCDF4": netCDF4.__version__,
        "copernicusmarine_cli": str(config.CMEMS_CLI),
    }

    # Forcing source
    forcing_path = config.PROJECT / "sample_ERA5_d0.083.nc"
    with xr.open_dataset(forcing_path) as ds:
        manifest["forcing"] = {
            "path": str(forcing_path),
            "sha256": sha256(forcing_path),
            "time": [str(t) for t in ds.time.values],
            "variables": list(ds.data_vars),
            "history": ds.attrs.get("history", ""),
            "description": "ERA5 reanalysis daily means from CDS, bilinearly regridded "
                           "to the GLORYS 1/12 degree grid; this is a reanalysis-forced "
                           "hindcast, not an operational forecast.",
        }

    # Scripts / code
    scripts = {}
    for p in sorted(SCRIPT_DIR.glob("*.py")):
        scripts[p.name] = sha256(p)
    manifest["scripts_sha256"] = scripts
    manifest["official_inference_sha256"] = sha256(config.PROJECT / "inference.py")
    manifest["model_weights_sha256"] = sha256(config.PROJECT / "WenHai.onnx")

    # Published reference values (context only)
    manifest["paper_reference_context"] = {
        "source": "ncomm_sourcedata F2/S5, 2020-2021, not this 2019 case",
        "wenhai_glory_sla_rmse_m": {"lead1": 0.01237, "lead10": 0.04695},
        "persistence_sla_rmse_m": {"lead1": 0.01966, "lead10": 0.06549},
        "note": "order-of-magnitude context only; SLA is anomaly-based, raw zos is SSH",
    }

    out = config.OUT_DIR / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: manifest[k] for k in
                      ("created", "download_complete", "truth_raw_files",
                       "truth_canonical_files")}, indent=2))
    print("written", out)


if __name__ == "__main__":
    main()

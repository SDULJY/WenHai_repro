"""Download GLORYS12V1 daily-mean truth for 2019-01-01..2019-01-11.

Run with the model environment interpreter (needs xarray):
  /root/autodl-tmp/WenHai/envs/wenhai/bin/python 02_download_truth.py --dates 2019-01-01

The Copernicus Marine CLI runs in an isolated venv.  Authentication must be
configured beforehand with `copernicusmarine login`; credentials are never
written by this script.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta

import xarray as xr

import config

LOG_DIR = config.WORK / "logs"
MANIFEST = LOG_DIR / "download_manifest.jsonl"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def auth_check():
    cmd = [str(config.CMEMS_CLI), "login", "--check-credentials-valid"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return p


def raw_file_ok(path, d):
    if not path.exists() or path.stat().st_size < 50_000_000:
        return False, "missing or too small"
    try:
        with xr.open_dataset(path) as ds:
            if ds.sizes.get("time") != 1:
                return False, f"time={ds.sizes.get('time')}"
            if ds.sizes.get("latitude") != 2041 or ds.sizes.get("longitude") != 4320:
                return False, f"grid={dict(ds.sizes)}"
            depth_dim = None
            for name in ("depth", "elevation"):
                if name in ds.dims:
                    depth_dim = name
                    break
            if depth_dim is None or ds.sizes[depth_dim] < 23:
                return False, f"depth={dict(ds.sizes)}"
            for v in config.VARS:
                if v not in ds:
                    return False, f"missing {v}"
            actual = str(ds.time.values[0])[:10]
            if actual != d.isoformat():
                return False, f"date {actual}"
    except Exception as exc:  # noqa: BLE001 - report and redownload
        return False, f"open failed: {exc}"
    return True, "ok"


def base_cmd(d, compress=True):
    cmd = [
        str(config.CMEMS_CLI), "subset",
        "--dataset-id", config.DATASET_ID,
        "--dataset-version", config.DATASET_VERSION,
    ]
    for v in config.VARS:
        cmd += ["--variable", v]
    cmd += [
        "--minimum-longitude", "-180", "--maximum-longitude", "180",
        "--minimum-latitude", "-80", "--maximum-latitude", "90",
        "--minimum-depth", "0", "--maximum-depth", "650",
        "--start-datetime", f"{d.isoformat()}T00:00:00",
        "--end-datetime", f"{d.isoformat()}T23:59:59",
        "--coordinates-selection-method", "inside",
        "--file-format", "netcdf",
        "--output-directory", str(config.RAW_DIR),
        "--output-filename", f"glorys_{d.isoformat()}.nc",
        "--disable-progress-bar",
        "--log-level", "INFO",
    ]
    if compress:
        cmd += ["--netcdf-compression-level", "4"]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="all",
                    help="'all' or comma-separated YYYY-MM-DD list")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    if not config.CMEMS_CLI.exists():
        sys.exit(f"missing CLI: {config.CMEMS_CLI}")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    p = auth_check()
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr)
        sys.exit("Copernicus Marine login required: run "
                 f"{config.CMEMS_CLI} login in an interactive terminal first")

    if args.dates == "all":
        dates = config.TRUTH_DATES
    else:
        dates = [date.fromisoformat(s.strip()) for s in args.dates.split(",")]

    cli_version = subprocess.run([str(config.CMEMS_CLI), "--version"],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
    print("CLI:", cli_version)

    failures = []
    with open(MANIFEST, "a") as man:
        for d in dates:
            path = config.raw_path(d)
            ok, reason = raw_file_ok(path, d)
            if ok:
                print(f"{d}: exists and verified ({reason}), skip")
                continue
            if path.exists():
                bad = path.with_suffix(path.suffix + f".invalid-{datetime.now():%Y%m%d%H%M%S}")
                path.rename(bad)
                print(f"{d}: existing file invalid ({reason}) -> {bad}")

            success = False
            for attempt in range(1, args.retries + 1):
                compress = attempt == 1  # first try with compression, then fallback
                cmd = base_cmd(d, compress=compress)
                log_base = LOG_DIR / f"download_{d.isoformat()}_attempt{attempt}"
                start = time.time()
                with open(f"{log_base}.json", "w") as out, open(f"{log_base}.err", "w") as err:
                    proc = subprocess.run(cmd, stdout=out, stderr=err, text=True,
                                          timeout=3600)
                elapsed = time.time() - start
                err_text = open(f"{log_base}.err", errors="replace").read()
                if proc.returncode == 0:
                    ok, reason = raw_file_ok(path, d)
                    if ok:
                        digest = sha256(path)
                        rec = {
                            "date": d.isoformat(),
                            "file": str(path),
                            "bytes": path.stat().st_size,
                            "sha256": digest,
                            "command": cmd,
                            "attempt": attempt,
                            "elapsed_s": round(elapsed, 1),
                            "cli_version": cli_version,
                            "timestamp": datetime.now().isoformat(),
                        }
                        man.write(json.dumps(rec) + "\n")
                        man.flush()
                        print(f"{d}: OK {path.stat().st_size} bytes in {elapsed:.1f}s")
                        success = True
                        break
                    print(f"{d}: CLI exit 0 but file invalid: {reason}")
                elif "username and password" in err_text or "Abort" in err_text:
                    sys.exit("authentication failed; run copernicusmarine login first")
                else:
                    print(f"{d}: attempt {attempt} failed rc={proc.returncode}")
                    tail = "\n".join(err_text.strip().splitlines()[-4:])
                    print(tail)
                if attempt < args.retries:
                    time.sleep(20 * attempt)
            if not success:
                failures.append(d.isoformat())

    if failures:
        sys.exit(f"failed dates: {failures}")
    print("all requested dates downloaded and verified")


if __name__ == "__main__":
    main()

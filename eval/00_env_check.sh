#!/bin/bash
# Record the evaluation environment before any download.
set -u
OUT=/root/autodl-tmp/wenhai_work/eval/logs/env_check.log
mkdir -p "$(dirname "$OUT")"
{
  echo "=== date ==="; date
  echo "=== disk ==="; df -h /root/autodl-tmp / | tail -3
  echo "=== memory ==="; free -g
  echo "=== cpus ==="; nproc
  echo "=== model env python ==="; /root/autodl-tmp/WenHai/envs/wenhai/bin/python -V
  echo "=== model env packages ==="
  /root/autodl-tmp/WenHai/envs/wenhai/bin/python - <<'PY'
import numpy, xarray, netCDF4, scipy, matplotlib
print("numpy", numpy.__version__)
print("xarray", xarray.__version__)
print("netCDF4", netCDF4.__version__)
print("scipy", scipy.__version__)
print("matplotlib", matplotlib.__version__)
PY
  echo "=== CMEMS CLI ==="
  /root/autodl-tmp/wenhai_work/eval/venv/bin/copernicusmarine --version
  echo "=== credentials ==="
  ls -la "$HOME/.copernicusmarine" 2>&1 || true
} | tee "$OUT"

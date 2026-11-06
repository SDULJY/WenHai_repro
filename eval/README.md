# WenHai vs GLORYS evaluation scripts

Order of execution (see [`../setup/step4_eval/REPORT.md`](../setup/step4_eval/REPORT.md)):

1. `00_env_check.sh` — record environment, disk, package versions.
2. `copernicusmarine login` (interactive, one time) — credentials stay in `~/.copernicusmarine`.
3. `01_manifest.py` — provenance/checksum manifest.
4. `02_download_truth.py --dates 2019-01-01` — canary day.
5. `03_qc_truth.py --date 2019-01-01` — coordinates, units, IC comparison; gate before the rest.
6. `02_download_truth.py --dates 2019-01-02,...` — remaining days.
7. `04_make_canonical.py` — 23-level canonical files matching the sample grid.
8. `05_evaluate.py --leads 0-10 --self-check` — model vs persistence metrics.
9. `06_mesoscale.py --leads 1,5,10` — Kuroshio Extension anomaly/EKE diagnostics.
10. `07_plots.py` — figures.
11. `01_manifest.py` again — final checksums/provenance.
12. `08_report.py` — `REPORT.md`.

Directories:

- Truth data: `/root/autodl-tmp/wenhai_data/glorys_2019_truth/{raw,canonical,qc}`
- Results: `/root/autodl-tmp/WenHai/setup/step4_eval/{results,figures}`
- Logs: `/root/autodl-tmp/wenhai_work/eval/logs`

Notes:

- The official model environment `/root/autodl-tmp/WenHai/envs/wenhai` is used read-only for analysis; `copernicusmarine` lives in the isolated venv.
- No analysis script writes into the model output directories.
- Metrics use per-variable/per-level masks, cos(latitude) area weights, and float64 accumulation. The persistence baseline is the official 2019-01-01 initial condition repeated.
- `zos` is evaluated as raw SSH (not the paper's SLA anomaly definition).

## Repository note

These scripts are copied from the original run environment. `config.py` contains
absolute paths (`/root/autodl-tmp/WenHai`, `/root/autodl-tmp/wenhai_data/...`,
and the isolated `copernicusmarine` venv). On another machine, adjust
`PROJECT`, `TRUTH_ROOT` and `CMEMS_CLI` in `config.py`, or create the venv at
the documented path. Large truth fields and model outputs are not committed.

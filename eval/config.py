"""Fixed configuration for the WenHai vs GLORYS evaluation."""
from datetime import date, timedelta
from pathlib import Path

PROJECT = Path("/root/autodl-tmp/WenHai")
WORK = Path("/root/autodl-tmp/wenhai_work/eval")
TRUTH_ROOT = Path("/root/autodl-tmp/wenhai_data/glorys_2019_truth")
RAW_DIR = TRUTH_ROOT / "raw"
CANON_DIR = TRUTH_ROOT / "canonical"
TRUTH_QC_DIR = TRUTH_ROOT / "qc"

OUT_DIR = PROJECT / "setup" / "step4_eval"
FIG_DIR = OUT_DIR / "figures"
RESULTS_DIR = OUT_DIR / "results"

INIT_PATH = PROJECT / "sample_GLORYS_23lev.nc"
MASK_PATH = PROJECT / "mask_GLORYS.nc"
MIN_NORM_PATH = PROJECT / "min_GLORYS.npy"
MAX_NORM_PATH = PROJECT / "max_GLORYS.npy"
MODEL_DIR = PROJECT / "init_20190101_10day"

INIT_DATE = date(2019, 1, 1)
TRUTH_DATES = [INIT_DATE + timedelta(days=d) for d in range(0, 11)]  # QC day + 10 leads
EVAL_DATES = [INIT_DATE + timedelta(days=d) for d in range(1, 11)]
LEADS = list(range(0, 11))  # 0 is the initial/reference comparison

VARS = ("thetao", "so", "uo", "vo", "zos")
VARS_3D = ("thetao", "so", "uo", "vo")
UNITS = {"thetao": "degC", "so": "1e-3", "uo": "m s-1", "vo": "m s-1", "zos": "m"}
CHANNEL0 = {"uo": 0, "vo": 23, "thetao": 46, "so": 69, "zos": 92}
NLEVELS = 23

# Fixed mesoscale region (Kuroshio Extension) and larger smoothing neighbourhood.
MESO_LAT = (30.0, 50.0)
MESO_LON = (130.0, 160.0)
MESO_PAD_LAT = (20.0, 60.0)
MESO_PAD_LON = (120.0, 170.0)
MESO_SMOOTH_DEG = 4.0

PRODUCT_ID = "GLOBAL_MULTIYEAR_PHY_001_030"
DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
DATASET_VERSION = "202311"
CMEMS_CLI = WORK / "venv" / "bin" / "copernicusmarine"


def channel(var: str, level: int = 0) -> int:
    if var == "zos":
        return CHANNEL0["zos"]
    return CHANNEL0[var] + level


def model_path(lead: int) -> Path:
    d = INIT_DATE + timedelta(days=lead)
    return MODEL_DIR / f"fcst{d:%Y%m%d}" / f"fcst{d:%Y%m%d}_lead{lead}_byWenHai.nc"


def date_for_lead(lead: int) -> date:
    return INIT_DATE + timedelta(days=lead)


def raw_path(d: date) -> Path:
    return RAW_DIR / f"glorys_{d:%Y-%m-%d}.nc"


def canonical_path(d: date) -> Path:
    return CANON_DIR / f"glorys_{d:%Y-%m-%d}.nc"

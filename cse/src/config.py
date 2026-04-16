"""Shared configuration constants for the CSE-CIC-IDS2018 port-443 flow experiment."""

import os
from pathlib import Path

CSE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CSE_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data" / "cse"

RESULTS_DIR = CSE_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = RESULTS_DIR / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MPL_CACHE_DIR = CACHE_DIR / "matplotlib"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR.resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Port-based filtering (an HTTPS/TLS proxy, not protocol validation)
PORT_FILTER = 443
BENIGN_LABEL = "Benign"

DEFAULT_TEST_SOURCE_FILES = (
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
)
TEST_SOURCE_FILES = tuple(
    file_name.strip()
    for file_name in os.getenv(
        "CSE_TEST_SOURCE_FILES",
        ",".join(DEFAULT_TEST_SOURCE_FILES),
    ).split(",")
    if file_name.strip()
)

# Target and metadata columns
LABEL_COLUMN = "Label"
TARGET = "label"
ATTACK_CAT = "attack_cat"

# Columns present in some CSVs that are not features
# (the Tuesday file has Flow ID / Src IP / Src Port / Dst IP)
ID_COLUMNS = ["Flow ID", "Src IP", "Src Port", "Dst IP"]
# Columns dropped after port filtering (constant or metadata)
METADATA_COLUMNS = ["Dst Port", "Protocol", "Timestamp"]

RANDOM_STATE = 42
CV_SPLITS = 5
BOOTSTRAP_ITERATIONS = 200
CALIBRATION_BINS = 10
PERMUTATION_REPEATS = 5
PERMUTATION_MAX_SAMPLES = 20000
SAMPLING_RATES = [1.0, 0.5, 0.25, 0.1]
SAMPLING_REPEATS = 3
MODEL_SELECTION_METRIC = "CV_PR_AUC_Mean"

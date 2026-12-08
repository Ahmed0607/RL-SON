"""Central configuration constants and relative paths for 5G SON RL."""

from pathlib import Path

# Repository root and standard directories
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
RUNS_DIR = RESULTS_DIR / "runs"
DOCS_DIR = ROOT_DIR / "docs"
COLAB_DIR = ROOT_DIR / "colab"

# Default artifact paths (v1 originals - never overwrite)
CLEAN_GAIN_BANK_PATH = DATA_DIR / "gain_bank_clean.npz"
V1_DATASET_PATH = DATA_DIR / "son_dataset.csv"
V1_DETECTOR_PATH = MODELS_DIR / "fault_detector.pkl"
V1_PPO_PATH = MODELS_DIR / "ppo_son_agent.zip"

# Network topology: 3 sites x 3 sectors = 9 cells
SITES = ("Site0", "Site1", "Site2")
SECTORS_PER_SITE = 3
CELL_NAMES = tuple(f"{site}_Sec{sec}" for site in SITES for sec in range(SECTORS_PER_SITE))
NUM_CELLS = len(CELL_NAMES)

# Site coordinates [x, y, z] in meters (Florence scene)
SITE_POSITIONS_V1 = {
    "Site0": (-75.0, -55.0, 38.0),
    "Site1": (100.0, -60.0, 28.0),
    "Site2": (0.0, 110.0, 25.0),
}
SITE_POSITIONS_CLEAN = {
    "Site0": (-75.0, -55.0, 38.0),
    "Site1": (100.0, -60.0, 36.0),
    "Site2": (0.0, 110.0, 35.0),
}
SECTOR_YAWS_DEG = (0.0, 120.0, 240.0)

# RF / Physical layer parameters
CARRIER_FREQ_HZ = 3.5e9
BANDWIDTH_HZ = 20e6
NUM_PRB = 52
NOISE_FIGURE_DB = 7.0
THERMAL_NOISE_DBM_HZ = -174.0

# Antenna & Power control space
TILT_LEVELS = (0.0, 5.0, 10.0, 15.0, 20.0)
DEFAULT_TILT_DEG = 10.0
DEFAULT_POWER_DBM = 40.0
FAILED_POWER_DBM = -100.0
POWER_MIN_DBM = 34.0
POWER_MAX_DBM = 48.0
POWER_PENALTY_REF_DBM = 43.0

# KPI thresholds
RLF_SINR_DB = -6.0
RLF_RSRP_DBM = -115.0
QOS_SINR_DB = 3.0
QOS_RSRP_DBM = -100.0
OUTDOOR_RSRP_THRESHOLD_DBM = -112.0

# Reproducibility seeds
SEEDS = (42, 101, 202, 303, 404)
GAIN_BANK_TRAIN_SEEDS = (42, 101, 102, 103, 104)
GAIN_BANK_TEST_SEEDS = (201, 202, 203)

# Phase K protocol: train / validation / test layout separation
# (see docs/protocol.md). Layouts 201-203 are frozen test layouts and may only
# be touched by the final evaluation script in Phase R.
VAL_SEEDS = (401, 402, 403)
TRAIN_SEEDS_V3 = tuple(GAIN_BANK_TRAIN_SEEDS) + tuple(range(301, 317))  # 21 layouts


def assert_no_test_seeds(seeds) -> None:
    """Raise ValueError if any held-out test layout seed appears in ``seeds``.

    Only pass *layout* seeds here. Agent/model seeds may legitimately include
    the number 202; the guard is about data leakage from layouts 201-203.
    """
    forbidden = set(GAIN_BANK_TEST_SEEDS)
    bad = sorted(set(int(s) for s in seeds) & forbidden)
    if bad:
        raise ValueError(
            "Held-out test layout seed(s) "
            f"{bad} must not be used for training, tuning, model selection or plotting. "
            "Use training layouts (42, 101-104, 301-316) or validation layouts (401-403)."
        )

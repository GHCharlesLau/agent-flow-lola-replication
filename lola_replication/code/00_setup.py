"""
00_setup.py — Package imports, path constants, and random seed initialization.

All numbered scripts (01-09) should import from this module:
    import sys, os; sys.path.insert(0, os.path.dirname(__file__))
    from setup import PROJECT_ROOT, DATA_DIR, ...
"""
import os
import random
import numpy as np

# ── Load .env ───────────────────────────────────────────────────
from pathlib import Path
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(_env_path)

# ── Project paths ────────────────────────────────────────────────
# PROJECT_ROOT points to lola_replication/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_EXTENSION = os.path.join(PROJECT_ROOT, "data", "extension")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
NOTES_DIR = os.path.join(PROJECT_ROOT, "notes")
OUTPUT_TABLES = os.path.join(PROJECT_ROOT, "output", "tables")
OUTPUT_FIGURES = os.path.join(PROJECT_ROOT, "output", "figures")
OUTPUT_PAPER = os.path.join(PROJECT_ROOT, "output", "paper")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Ensure output directories exist
for d in [DATA_PROCESSED, DATA_EXTENSION, MODELS_DIR, NOTES_DIR,
          OUTPUT_TABLES, OUTPUT_FIGURES, OUTPUT_PAPER, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Data file paths ──────────────────────────────────────────────
CONFIRMATORY_CSV = os.path.join(DATA_RAW, "upworthy-archive-confirmatory-packages-03.12.2020.csv")
EXPLORATORY_CSV = os.path.join(DATA_RAW, "upworthy-archive-exploratory-packages-03.12.2020.csv")
HOLDOUT_CSV = os.path.join(DATA_RAW, "upworthy-archive-holdout-packages-03.12.2020.csv")

# ── Random seed ──────────────────────────────────────────────────
SEED = 42


def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── Paper defaults ───────────────────────────────────────────────
# From Ye et al. (2025) Table 2
PAPER_N_TESTS = 17_681
PAPER_N_PACKAGES = 77_245
PAPER_TOTAL_IMPRESSIONS = 277_338_713
PAPER_TOTAL_CLICKS = 3_741_517

# Algorithm hyperparameters (paper defaults)
ALPHA_DEFAULT = 0.08
N_MAX_DEFAULT = 1000

# Hyperparameter tuning grids
ALPHA_GRID = [0.02, 0.04, 0.06, 0.08, 0.10]
N_MAX_GRID = [600, 800, 1000, 1200, 1400]

# Experiment parameters
TAU_VALUES = [50, 100, 200, 400, 600, 800, 1000]

# Train / validation / test split (chronological)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

# E&C exploration proportions
EC_RHO_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
EC_RHO_DEFAULT = 0.3

# ── Init ─────────────────────────────────────────────────────────
set_seed()
print(f"Project root: {PROJECT_ROOT}")
print(f"Random seed: {SEED}")
print(f"CUDA available: ", end="")
try:
    import torch
    print(torch.cuda.is_available())
except ImportError:
    print("torch not installed")

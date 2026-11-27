"""Shared constants. Every script reads the seed and paths from here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

TRAIN_NAME = "used_car_train_20200313.csv"
TEST_A_NAME = "used_car_testA_20200313.csv"
TEST_B_NAME = "used_car_testB_20200421.csv"

SEED = 20261026
SENSITIVITY_SEEDS = (20261026, 20261027, 20261028)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20

MIN_LEVEL_COUNT = 50
NAME_DROP_RATIO = 0.20
POWER_CAP = 600
KNN_SUBSAMPLE = 20000
KNN_GRID = (5, 11, 21, 41, 81)
RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
LASSO_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)

ANON_COLS = tuple(f"v_{i}" for i in range(15))
LEAKAGE_CORR = 0.98

"""Shared configuration; all data paths are relative to this project."""
from pathlib import Path
SEED=20261026
TARGET="price"
FAST=False
FAST_N_ROWS=20000
TRAIN_FILE=Path(__file__).resolve().parents[1]/"data/raw/used_car_train_20200313.csv"

"""
Data loading and cleaning (Section 6 of the design; owner: Member A).

Every rule here is deterministic and uses no information from `price`,
so it can be applied to the whole file before splitting without leakage.
Rules that DO use the target (group statistics, target encoding) live in
features.py and are always fitted inside a training fold.
"""
import numpy as np
import pandas as pd

from . import config

# Anonymised continuous features v_0 ... v_14
V_COLS = [f"v_{i}" for i in range(15)]
# Low-cardinality categorical codes documented in the field dictionary
CAT_COLS = ["bodyType", "fuelType", "gearbox", "notRepairedDamage"]
# High-cardinality anonymised codes
HIGHCARD_COLS = ["name", "model", "brand", "regionCode"]


def load_raw(path=None, nrows=None):
    """Read the space-separated Tianchi file."""
    path = path or config.TRAIN_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download used_car_train_20200313.csv from "
            "https://tianchi.aliyun.com/dataset/220539 and place it in data/."
        )
    return pd.read_csv(path, sep=" ", nrows=nrows)


def _parse_yyyymmdd(series):
    """
    Parse integer dates such as 20160304.
    About 10% of regDate values have month '00' (unknown month). We set the
    month to 01 and return a flag so the model can still use the year.
    """
    s = series.astype("Int64").astype(str).str.zfill(8)
    month_missing = s.str[4:6] == "00"
    s = s.where(~month_missing, s.str[:4] + "01" + s.str[6:])
    dates = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    return dates, month_missing.astype(int)


def clean(df, verbose=True):
    """
    Apply the cleaning steps of Section 6 and return a new DataFrame.

    Steps
    -----
    1. notRepairedDamage: '-' -> NaN, cast to float.
    2. Drop seller and offerType (constant or near-constant).
    3. Parse regDate / creatDate; flag unknown registration month.
    4. power: 0 -> NaN (not a real engine power); cap at 600 (documented range).
    5. Missing categorical codes are kept as NaN here; each model family
       decides how to treat them (explicit level for trees, indicator +
       mode for linear models).
    """
    df = df.copy()
    log = {}

    # 1. '-' is the missing-value code in notRepairedDamage
    log["notRepairedDamage_dash"] = int((df["notRepairedDamage"].astype(str) == "-").sum())
    df["notRepairedDamage"] = pd.to_numeric(
        df["notRepairedDamage"].replace("-", np.nan), errors="coerce"
    )

    # 2. Near-constant columns carry no information
    for col in ["seller", "offerType"]:
        if col in df:
            log[f"{col}_value_counts"] = df[col].value_counts().to_dict()
    df = df.drop(columns=[c for c in ["seller", "offerType"] if c in df])

    # 3. Dates
    df["reg_dt"], df["regDate_month_missing"] = _parse_yyyymmdd(df["regDate"])
    df["creat_dt"], _ = _parse_yyyymmdd(df["creatDate"])
    log["regDate_month_missing"] = int(df["regDate_month_missing"].sum())

    # 4. Engine power anomalies
    df["power_zero"] = (df["power"] == 0).astype(int)
    df["power_capped"] = (df["power"] > 600).astype(int)
    log["power_zero"] = int(df["power_zero"].sum())
    log["power_gt600"] = int(df["power_capped"].sum())
    df["power"] = df["power"].astype(float).where(df["power"] > 0, np.nan).clip(upper=600)

    # Missing indicators for linear models (trees use NaN natively)
    for col in CAT_COLS + ["model"]:
        df[f"{col}_isna"] = df[col].isna().astype(int)

    if verbose:
        print("[clean] summary:", log)
    df.attrs["clean_log"] = log
    return df


def load_clean(nrows=None, verbose=True):
    """Convenience wrapper: load + clean, optional FAST subsample."""
    df = load_raw(nrows=nrows)
    if config.FAST and len(df) > config.FAST_N_ROWS:
        df = df.sample(config.FAST_N_ROWS, random_state=config.SEED).reset_index(drop=True)
    return clean(df, verbose=verbose)

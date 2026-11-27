"""
Feature engineering (Section 7 of the design).
Owners: Member A (groups G1, G2, G4) and Member D (groups G3, G5).

Design principle
----------------
`FeatureBuilder` is fitted on a TRAINING set only and then applied to any
other set. Everything that uses `price` (group G3) is computed
out-of-fold on the training set itself, so a training row never sees its own
target. This prevents the target leakage that makes many public solutions to
this competition over-optimistic.

Feature groups (used for the ablation study in 03_ml_models.py)
---------------------------------------------------------------
BASE : raw documented attributes, always kept
G1   : time (vehicle age, registration / listing calendar)
G2   : usage and condition (km per year, power transforms, interactions)
G3   : out-of-fold target statistics (brand / model price level, target encoding)
G4   : label-free encodings (frequency encoding, region prefix)
G5   : anonymised v-features (raw, PCA, pairwise products)
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from . import config
from .clean import V_COLS

BASE_COLS = [
    "power", "kilometer", "bodyType", "fuelType", "gearbox", "notRepairedDamage",
    "brand", "model", "regDate_month_missing", "power_zero", "power_capped",
]

V_PRODUCTS = [("v_0", "v_3"), ("v_0", "v_12"), ("v_3", "v_12"), ("v_0", "v_8"), ("v_3", "v_8")]
N_PCA = 3
TE_SMOOTHING = 20      # m in the smoothed mean (n*mean + m*global) / (n + m)
MIN_GROUP_N = 5        # median / std are set to NaN for groups smaller than this


# ---------------------------------------------------------------------------
# Label-free feature groups (G1, G2): row-wise, no fitting needed
# ---------------------------------------------------------------------------
def add_time_features(df):
    """G1: vehicle age at listing and calendar features."""
    out = pd.DataFrame(index=df.index)
    age_days = (df["creat_dt"] - df["reg_dt"]).dt.days
    out["age_days"] = age_days.where(age_days >= 0)          # negative age = data error
    out["age_years"] = out["age_days"] / 365.25
    out["reg_year"] = df["reg_dt"].dt.year
    out["reg_month"] = df["reg_dt"].dt.month.where(df["regDate_month_missing"] == 0)
    out["creat_month"] = df["creat_dt"].dt.month
    out["creat_weekday"] = df["creat_dt"].dt.weekday
    return out


def add_usage_features(df, time_feats):
    """G2: usage intensity, power transforms and interactions."""
    out = pd.DataFrame(index=df.index)
    age = time_feats["age_years"]
    out["km_per_year"] = df["kilometer"] / age.clip(lower=0.25)
    out["log_power"] = np.log1p(df["power"])
    out["power_bin"] = (df["power"] // 20).clip(upper=30)
    out["power_x_age"] = df["power"] * age
    out["km_x_age"] = df["kilometer"] * age
    return out


# ---------------------------------------------------------------------------
# Fitted feature groups (G3, G4, G5)
# ---------------------------------------------------------------------------
def _age_bucket(age_years):
    return np.floor(age_years.clip(0, 20)).astype("float")


def _group_stats(keys, y_log, min_n=MIN_GROUP_N, m=TE_SMOOTHING):
    """Mean (smoothed), median and std of log-price per key."""
    g = pd.DataFrame({"k": keys.values, "y": y_log.values}).groupby("k")["y"]
    stats = pd.DataFrame({"n": g.size(), "mean": g.mean(), "median": g.median(), "std": g.std()})
    prior = y_log.mean()
    stats["mean"] = (stats["n"] * stats["mean"] + m * prior) / (stats["n"] + m)
    small = stats["n"] < min_n
    stats.loc[small, ["median", "std"]] = np.nan
    return stats, prior


class FeatureBuilder:
    """
    Build the model matrix.

    Parameters
    ----------
    groups : tuple of {"G1", "G2", "G3", "G4", "G5"}
        Feature groups to include (BASE is always included).
    """

    TE_KEYS = ["brand", "model", "name", "regionCode", "brand_age"]

    def __init__(self, groups=("G1", "G2", "G3", "G4", "G5"), seed=config.SEED):
        self.groups = tuple(groups)
        self.seed = seed

    # -- helpers ------------------------------------------------------------
    def _keys(self, df, time_feats):
        """Grouping keys for target statistics."""
        keys = df[["brand", "model", "name", "regionCode"]].copy()
        keys["brand_age"] = (
            df["brand"].astype(str) + "_" + _age_bucket(time_feats["age_years"]).astype(str)
        )
        return keys

    def _apply_target_stats(self, keys, stats_by_key, prior):
        out = pd.DataFrame(index=keys.index)
        for k in self.TE_KEYS:
            st = stats_by_key[k]
            mapped = keys[k].map(st["mean"])
            out[f"te_{k}_mean"] = mapped.fillna(prior)       # unseen level -> global prior
            if k in ("brand", "model", "brand_age"):
                out[f"te_{k}_median"] = keys[k].map(st["median"])
                out[f"te_{k}_std"] = keys[k].map(st["std"])
        return out

    # -- fit / transform ----------------------------------------------------
    def fit_transform(self, df):
        """Fit on a training DataFrame (must contain `price`) and return its features.
        Target statistics for the training rows are produced out-of-fold."""
        y_log = np.log1p(df[config.TARGET])
        t = add_time_features(df)
        X = self._label_free(df, t, fit=True)

        if "G3" in self.groups:
            keys = self._keys(df, t)
            # (a) statistics on the full training set, used later for new data
            self.stats_ = {k: _group_stats(keys[k], y_log)[0] for k in self.TE_KEYS}
            self.prior_ = y_log.mean()
            # (b) out-of-fold statistics for the training rows themselves
            oof = []
            kf = KFold(5, shuffle=True, random_state=self.seed)
            for tr, va in kf.split(df):
                st = {k: _group_stats(keys[k].iloc[tr], y_log.iloc[tr])[0] for k in self.TE_KEYS}
                prior = y_log.iloc[tr].mean()
                oof.append(self._apply_target_stats(keys.iloc[va], st, prior))
            X = X.join(pd.concat(oof).loc[df.index])
        self.columns_ = list(X.columns)
        return X

    def transform(self, df):
        """Apply to new data using statistics learned in fit_transform."""
        t = add_time_features(df)
        X = self._label_free(df, t, fit=False)
        if "G3" in self.groups:
            keys = self._keys(df, t)
            X = X.join(self._apply_target_stats(keys, self.stats_, self.prior_))
        return X[self.columns_]

    def _label_free(self, df, t, fit):
        """BASE + G1 + G2 + G4 + G5 (no target used; G4/G5 fitted on training data)."""
        parts = [df[BASE_COLS]]
        if "G1" in self.groups:
            parts.append(t)
        if "G2" in self.groups:
            parts.append(add_usage_features(df, t))
        if "G4" in self.groups:
            g4 = pd.DataFrame(index=df.index)
            for c in ["name", "model", "brand", "regionCode"]:
                if fit:
                    setattr(self, f"freq_{c}_", df[c].value_counts())
                g4[f"freq_{c}"] = df[c].map(getattr(self, f"freq_{c}_")).fillna(0)
            g4["region_prefix"] = df["regionCode"] // 1000   # coarse city / province proxy
            parts.append(g4)
        if "G5" in self.groups:
            g5 = df[V_COLS].copy()
            for a, b in V_PRODUCTS:
                g5[f"{a}_x_{b}"] = df[a] * df[b]
            if fit:
                self.v_scaler_ = StandardScaler().fit(df[V_COLS])
                self.v_pca_ = PCA(N_PCA, random_state=self.seed).fit(self.v_scaler_.transform(df[V_COLS]))
            pcs = self.v_pca_.transform(self.v_scaler_.transform(df[V_COLS]))
            for i in range(N_PCA):
                g5[f"v_pca_{i}"] = pcs[:, i]
            parts.append(g5)
        return pd.concat(parts, axis=1)


def group_of(col):
    """Return the feature group of a column name (used in the ablation and SHAP plots)."""
    if col in BASE_COLS:
        return "BASE"
    if col in ["age_days", "age_years", "reg_year", "reg_month", "creat_month", "creat_weekday"]:
        return "G1"
    if col in ["km_per_year", "log_power", "power_bin", "power_x_age", "km_x_age"]:
        return "G2"
    if col.startswith("te_"):
        return "G3"
    if col.startswith("freq_") or col == "region_prefix":
        return "G4"
    if col.startswith("v_"):
        return "G5"
    return "OTHER"

"""Train-only design matrix.

SaleID is never a column. `name` is dropped when it behaves like a row id.
Category levels, medians, scales, and the listing-date reference come from
the training split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ANON_COLS, MIN_LEVEL_COUNT, NAME_DROP_RATIO, POWER_CAP

VEHICLE_CATS = ("model", "brand", "bodyType", "fuelType", "gearbox", "notRepairedDamage")
CONTEXT_CATS = ("regionCode", "seller", "offerType")
SMALL_CATS = ("gearbox", "notRepairedDamage")

# Column groups after engineering, before one-hot. Indicators stay 0/1.
VEHICLE_NUM = (
    "car_age_years",
    "car_age_missing",
    "kilometer",
    "power_clean",
    "power_is_zero",
    "power_over_cap",
)
CONTEXT_NUM = ("listing_lag_days", "listing_lag_missing")
SMALL_NUM = VEHICLE_NUM
KNN_NUM = ("car_age_years", "kilometer", "power_clean", "listing_lag_days")
SCALED_NUM = (
    "car_age_years",
    "kilometer",
    "power_clean",
    "listing_lag_days",
    *ANON_COLS,
)


def _levels(series: pd.Series) -> pd.Series:
    text = series.astype("string").fillna("missing")
    return text.astype(str)


def _damage_levels(series: pd.Series) -> pd.Series:
    text = series.astype("string").fillna("missing").astype(str)
    return text.replace({"-": "missing", "nan": "missing"})


def _parse_yyyymmdd(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


class Designer:
    def __init__(self, min_count: int = MIN_LEVEL_COUNT, name_drop_ratio: float = NAME_DROP_RATIO):
        self.min_count = min_count
        self.name_drop_ratio = name_drop_ratio
        self.fitted = False

    def fit(self, train: pd.DataFrame) -> "Designer":
        if "price" not in train.columns:
            raise ValueError("Designer.fit expects the labelled training split.")
        self.ref_date_ = _parse_yyyymmdd(train["creatDate"]).max()
        if pd.isna(self.ref_date_):
            raise ValueError("Training listing dates are all invalid.")
        eng = self._engineer(train)
        self.name_unique_ratio_ = float(train["name"].nunique(dropna=False) / len(train))
        self.drop_name_ = self.name_unique_ratio_ > self.name_drop_ratio

        self.keep_levels_: dict[str, list[str]] = {}
        cat_cols = list(VEHICLE_CATS) + list(CONTEXT_CATS)
        for col in cat_cols:
            counts = eng[col].value_counts()
            keep = sorted(counts[counts >= self.min_count].index.tolist())
            self.keep_levels_[col] = keep

        self.medians_: dict[str, float] = {}
        num_cols = list(VEHICLE_NUM) + list(CONTEXT_NUM) + list(ANON_COLS)
        for col in num_cols:
            med = float(np.nanmedian(eng[col].to_numpy(dtype=float)))
            if np.isnan(med):
                med = 0.0
            self.medians_[col] = med

        imputed = self._impute(eng)
        products = self._products(imputed)
        self.means_: dict[str, float] = {}
        self.scales_: dict[str, float] = {}
        for col in list(SCALED_NUM) + list(products.columns):
            values = products[col].to_numpy(dtype=float) if col in products.columns else imputed[col].to_numpy(dtype=float)
            mean = float(values.mean())
            scale = float(values.std(ddof=0))
            if scale == 0.0 or np.isnan(scale):
                scale = 1.0
            self.means_[col] = mean
            self.scales_[col] = scale
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Call fit on the training split first.")
        eng = self._engineer(frame)
        imputed = self._impute(eng)
        products = self._products(imputed)
        scaled = self._scale(imputed, products)
        blocks, names = self._assemble(imputed, scaled, products)
        x = np.column_stack(blocks) if blocks else np.zeros((len(frame), 0))
        if not np.isfinite(x).all():
            raise ValueError("Design matrix contains non-finite values.")
        # Constant columns are dropped from the training fit and must be
        # dropped with the stored mask so validation uses the same columns.
        if not hasattr(self, "keep_cols_"):
            keep = x.std(axis=0) > 0
            self.keep_cols_ = keep
            self.feature_names_ = [n for n, flag in zip(names, keep) if flag]
            self.slices_ = self._slices(self.feature_names_)
        else:
            keep = self.keep_cols_
            if x.shape[1] != len(keep):
                raise ValueError("Column count changed between fit and transform.")
        x = x[:, keep]
        banned = ("SaleID", "price", "name", "regDate", "creatDate")
        for name in self.feature_names_:
            if name in banned or name.startswith("name="):
                raise ValueError(f"Banned column entered the design matrix: {name}")
        return x

    def columns(self, matrix: np.ndarray, key: str) -> np.ndarray:
        return np.ascontiguousarray(matrix[:, self.slices_[key]])

    def fit_transform(self, train: pd.DataFrame) -> np.ndarray:
        self.fit(train)
        # Reset the column mask so it is learned on this training matrix.
        if hasattr(self, "keep_cols_"):
            del self.keep_cols_
        return self.transform(train)

    def _engineer(self, frame: pd.DataFrame) -> pd.DataFrame:
        reg = _parse_yyyymmdd(frame["regDate"])
        listed = _parse_yyyymmdd(frame["creatDate"])
        age_days = (listed - reg).dt.days.astype(float)
        age_days = age_days.where(age_days >= 0)
        lag_days = (self.ref_date_ - listed).dt.days.astype(float)
        power = frame["power"].astype(float)
        out = pd.DataFrame(index=frame.index)
        out["car_age_years"] = age_days / 365.25
        out["car_age_missing"] = out["car_age_years"].isna().astype(float)
        out["listing_lag_days"] = lag_days
        out["listing_lag_missing"] = out["listing_lag_days"].isna().astype(float)
        out["kilometer"] = frame["kilometer"].astype(float)
        out["power_is_zero"] = (power == 0).astype(float)
        out["power_over_cap"] = (power > POWER_CAP).astype(float)
        out["power_clean"] = power.where((power > 0) & (power <= POWER_CAP))
        for col in ANON_COLS:
            out[col] = frame[col].astype(float)
        for col in ("model", "brand", "bodyType", "fuelType", "gearbox", "regionCode", "seller", "offerType"):
            out[col] = _levels(frame[col])
        out["notRepairedDamage"] = _damage_levels(frame["notRepairedDamage"])
        out["body_for_interaction"] = out["bodyType"]
        return out

    def _impute(self, eng: pd.DataFrame) -> pd.DataFrame:
        out = eng.copy()
        for col, med in self.medians_.items():
            out[col] = out[col].fillna(med)
        return out

    def _pool(self, values: pd.Series, col: str) -> np.ndarray:
        keep = set(self.keep_levels_[col])
        raw = values.to_numpy()
        return np.where(np.isin(raw, list(keep)) if keep else np.zeros(len(raw), dtype=bool), raw, "other")

    def _products(self, imputed: pd.DataFrame) -> pd.DataFrame:
        age = imputed["car_age_years"].to_numpy(dtype=float)
        km = imputed["kilometer"].to_numpy(dtype=float)
        power = imputed["power_clean"].to_numpy(dtype=float)
        data = {"age_x_km": age * km}
        body = self._pool(imputed["bodyType"], "bodyType")
        levels = self.keep_levels_["bodyType"] + ["other"]
        for lev in levels:
            data[f"power_x_body={lev}"] = power * (body == lev).astype(float)
        return pd.DataFrame(data, index=imputed.index)

    def _scale(self, imputed: pd.DataFrame, products: pd.DataFrame) -> dict[str, np.ndarray]:
        scaled = {}
        for col in SCALED_NUM:
            values = imputed[col].to_numpy(dtype=float)
            scaled[col] = (values - self.means_[col]) / self.scales_[col]
        for col in products.columns:
            values = products[col].to_numpy(dtype=float)
            scaled[col] = (values - self.means_[col]) / self.scales_[col]
        return scaled

    def _one_hot(self, values: np.ndarray, col: str) -> tuple[np.ndarray, list[str]]:
        levels = self.keep_levels_[col] + ["other"]
        pooled = np.where(np.isin(values, self.keep_levels_[col]), values, "other")
        index = {lev: i for i, lev in enumerate(levels)}
        codes = np.fromiter((index[v] for v in pooled), dtype=np.int32, count=len(pooled))
        x = np.zeros((len(pooled), len(levels)), dtype=np.float64)
        x[np.arange(len(pooled)), codes] = 1.0
        names = [f"{col}={lev}" for lev in levels]
        return x, names

    def _assemble(self, imputed, scaled, products) -> tuple[list[np.ndarray], list[str]]:
        blocks: list[np.ndarray] = []
        names: list[str] = []

        def add_num(col: str, source: str):
            if source == "binary":
                blocks.append(imputed[col].to_numpy(dtype=float).reshape(-1, 1))
            else:
                blocks.append(scaled[col].reshape(-1, 1))
            names.append(col)

        binary = {"car_age_missing", "power_is_zero", "power_over_cap", "listing_lag_missing"}
        ordered_num = list(VEHICLE_NUM) + list(CONTEXT_NUM) + list(ANON_COLS)
        for col in ordered_num:
            add_num(col, "binary" if col in binary else "scaled")
        for col in products.columns:
            add_num(col, "scaled")
        for col in list(VEHICLE_CATS) + list(CONTEXT_CATS):
            block, block_names = self._one_hot(imputed[col].to_numpy(), col)
            blocks.append(block)
            names.extend(block_names)
        return blocks, names

    def _slices(self, names: list[str]) -> dict[str, np.ndarray]:
        def idx(pred) -> np.ndarray:
            return np.array([i for i, name in enumerate(names) if pred(name)], dtype=int)

        def is_vehicle(name: str) -> bool:
            if name in VEHICLE_NUM:
                return True
            return any(name.startswith(f"{col}=") for col in VEHICLE_CATS)

        def is_context(name: str) -> bool:
            if name in CONTEXT_NUM:
                return True
            return any(name.startswith(f"{col}=") for col in CONTEXT_CATS)

        def is_anon(name: str) -> bool:
            return name in ANON_COLS

        def is_interaction(name: str) -> bool:
            return name == "age_x_km" or name.startswith("power_x_body=")

        def is_small(name: str) -> bool:
            if name in SMALL_NUM:
                return True
            return any(name.startswith(f"{col}=") for col in SMALL_CATS)

        def is_knn(name: str) -> bool:
            return name in KNN_NUM

        vehicle = idx(is_vehicle)
        context = idx(is_context)
        anon = idx(is_anon)
        interaction = idx(is_interaction)
        return {
            "small": idx(is_small),
            "vehicle": vehicle,
            "vehicle_context": np.concatenate([vehicle, context]),
            "full": np.concatenate([vehicle, context, anon]),
            "poly": np.concatenate([vehicle, context, interaction]),
            "poly_full": np.concatenate([vehicle, context, anon, interaction]),
            "knn": idx(is_knn),
            "knn_full": np.concatenate([idx(is_knn), anon]),
        }

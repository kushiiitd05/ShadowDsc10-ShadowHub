"""Real Rossmann Store Sales feature engineering (standard, well-known approach for this competition).

Builds date parts, promo/competition timing features from CompetitionOpenSince*/Promo2Since*, state/school
holiday encoding, store type/assortment encoding, and a cross-fitted Store target encoding on log1p(Sales).
Pure functions; never mutates inputs. Run with `python3 -I features.py` (no third-party code in cwd).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def merge_store(df: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    return df.merge(store, on="Store", how="left")


def add_date_parts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out["Year"] = out["Date"].dt.year
    out["Month"] = out["Date"].dt.month
    out["Day"] = out["Date"].dt.day
    out["WeekOfYear"] = out["Date"].dt.isocalendar().week.astype(int)
    out["DayOfWeek"] = out["Date"].dt.dayofweek + 1  # 1=Mon .. 7=Sun, matches Kaggle's own DayOfWeek
    return out


def add_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    since_year = out["CompetitionOpenSinceYear"]
    since_month = out["CompetitionOpenSinceMonth"]
    months_open = (out["Year"] - since_year) * 12 + (out["Month"] - since_month)
    out["CompetitionOpenMonths"] = months_open.where(since_year.notna() & since_month.notna(), np.nan)
    out["CompetitionOpenMonths"] = out["CompetitionOpenMonths"].clip(lower=0)
    out["HasCompetition"] = out["CompetitionOpenMonths"].notna().astype("int8")
    out["CompetitionOpenMonths"] = out["CompetitionOpenMonths"].fillna(-1)
    out["CompetitionDistance"] = out["CompetitionDistance"].fillna(out["CompetitionDistance"].median())
    out["CompetitionDistanceLog"] = np.log1p(out["CompetitionDistance"])
    return out


def add_promo2_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    since_year = out["Promo2SinceYear"]
    since_week = out["Promo2SinceWeek"]
    weeks_open = (out["Year"] - since_year) * 52 + (out["WeekOfYear"] - since_week)
    out["Promo2OpenWeeks"] = weeks_open.where(out["Promo2"].eq(1) & since_year.notna() & since_week.notna(), np.nan)
    out["Promo2OpenWeeks"] = out["Promo2OpenWeeks"].clip(lower=0).fillna(-1)
    month_str = out["Month"].map(lambda m: MONTH_ABBR[int(m) - 1])
    interval = out["PromoInterval"].fillna("")
    out["IsPromo2Month"] = [
        int(p == 1 and isinstance(iv, str) and ms in iv.split(","))
        for p, iv, ms in zip(out["Promo2"], interval, month_str)
    ]
    out["IsPromo2Month"] = out["IsPromo2Month"].astype("int8")
    return out


def add_holiday_encoding(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["StateHoliday"] = out["StateHoliday"].astype(str).replace({"0": "0", "nan": "0"})
    out["StateHolidayCat"] = out["StateHoliday"].map({"0": 0, "a": 1, "b": 2, "c": 3}).fillna(0).astype("int8")
    out["SchoolHoliday"] = out["SchoolHoliday"].fillna(0).astype("int8")
    return out


def add_store_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["StoreTypeCat"] = out["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3}).fillna(0).astype("int8")
    out["AssortmentCat"] = out["Assortment"].map({"a": 0, "b": 1, "c": 2}).fillna(0).astype("int8")
    out["Promo2"] = out["Promo2"].fillna(0).astype("int8")
    return out


def fill_open(df: pd.DataFrame) -> pd.DataFrame:
    """Documented Kaggle convention for this competition: a missing Open on a weekday test row means open."""
    out = df.copy()
    out["Open"] = out["Open"].fillna(1).astype("int8")
    return out


def engineer(df: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    out = merge_store(df, store)
    out = fill_open(out)
    out = add_date_parts(out)
    out = add_competition_features(out)
    out = add_promo2_features(out)
    out = add_holiday_encoding(out)
    out = add_store_categoricals(out)
    return out


FEATURE_COLUMNS = [
    "Store", "DayOfWeek", "Open", "Promo", "StateHolidayCat", "SchoolHoliday",
    "StoreTypeCat", "AssortmentCat", "CompetitionDistanceLog", "HasCompetition", "CompetitionOpenMonths",
    "Promo2", "Promo2OpenWeeks", "IsPromo2Month", "Year", "Month", "Day", "WeekOfYear",
]


def cross_fit_store_te(train_store: pd.Series, train_log_target: pd.Series, apply_store: pd.Series, seed: int,
                        n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted mean target encoding of Store on log1p(Sales); (train_te, applied_te). Pure, no mutation."""
    from sklearn.model_selection import KFold

    train_store = train_store.reset_index(drop=True)
    train_log_target = train_log_target.reset_index(drop=True)
    global_mean = float(train_log_target.mean())
    train_te = np.full(len(train_store), global_mean, dtype="float64")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, hold_idx in kf.split(train_store):
        means = train_log_target.iloc[fit_idx].groupby(train_store.iloc[fit_idx]).mean()
        train_te[hold_idx] = train_store.iloc[hold_idx].map(means).fillna(global_mean).to_numpy()
    full_means = train_log_target.groupby(train_store).mean()
    applied_te = apply_store.map(full_means).fillna(global_mean).to_numpy()
    return train_te, applied_te

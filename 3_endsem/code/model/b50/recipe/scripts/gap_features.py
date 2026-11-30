"""Three cheap feature additions identified by the gap analysis (course `eda_pipeline.py`, read-only reference):

1. Per-store x DOW (x DOW+Promo) historical Sales/Customers means -- analogue of the course's
   HistHubDOWOrdersMean / HistHubDOWPromoOrdersMean / HistHubDOWSessionsMean family (`_conditional_history`).
2. Historical Sales-per-Customer ("conversion") mean per store, using the real `Customers` column
   (currently unused entirely in this project) -- analogue of the course's Conversion_*D_Mean family.
3. Renovation/closure-gap flag for the 180 real stores with a 2014-07-01..2014-12-31 missing block
   (confirmed present in the real train.csv) -- analogue of `historical_state`'s WasClosedForRenovation2014
   / DaysSinceRenovationReopen.

Same duality as `lag_features.py`: training rows use an EXPANDING statistic strictly before their own
date (leakage-safe because it only ever looks backward); holdout/test rows share one frozen `origin` and
get a single per-group value computed from history up to that origin, broadcast across the block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RENOVATION_START = pd.Timestamp("2014-07-01")
RENOVATION_END = pd.Timestamp("2014-12-31")
RENOVATION_ORIGIN_FLOOR = pd.Timestamp("2015-01-01")


def _expanding_group_mean(df_open_sorted: pd.DataFrame, group_cols: list[str], value_col: str, out_col: str) -> np.ndarray:
    """Mean of value_col over strictly-prior rows (by the frame's own row order) within each group."""
    g = df_open_sorted.groupby(group_cols)[value_col]
    prior_sum = g.cumsum() - df_open_sorted[value_col]
    prior_count = g.cumcount()
    return (prior_sum / prior_count.replace(0, np.nan)).to_numpy()


def add_hist_dow_training(df: pd.DataFrame, train_raw: pd.DataFrame) -> pd.DataFrame:
    """Training mode: expanding per-row Store x DOW (x DOW+Promo) Sales/Customers means + store conversion mean.

    `train_raw` supplies Customers (not merged into df by features.py) and must be the same open-day rows as df.
    """
    base = train_raw[["Store", "Date", "Sales", "Customers", "Open", "Promo"]].copy()
    base = base[base["Open"] == 1].sort_values("Date").reset_index(drop=True)
    base["DayOfWeek"] = base["Date"].dt.dayofweek + 1
    base["Conversion"] = np.where(base["Customers"] > 0, base["Sales"] / base["Customers"], np.nan)

    base["HistDOWSalesMean"] = _expanding_group_mean(base, ["Store", "DayOfWeek"], "Sales", "HistDOWSalesMean")
    base["HistDOWCustomersMean"] = _expanding_group_mean(base, ["Store", "DayOfWeek"], "Customers", "HistDOWCustomersMean")
    base["HistDOWPromoSalesMean"] = _expanding_group_mean(base, ["Store", "DayOfWeek", "Promo"], "Sales", "HistDOWPromoSalesMean")
    base["HistDOWPromoCustomersMean"] = _expanding_group_mean(base, ["Store", "DayOfWeek", "Promo"], "Customers", "HistDOWPromoCustomersMean")
    conv_valid = base.dropna(subset=["Conversion"]).sort_values("Date")
    conv_mean = _expanding_group_mean(conv_valid, ["Store"], "Conversion", "HistConversionMean")
    base.loc[conv_valid.index, "HistConversionMean"] = conv_mean

    new_cols = ["HistDOWSalesMean", "HistDOWCustomersMean", "HistDOWPromoSalesMean", "HistDOWPromoCustomersMean", "HistConversionMean"]
    lookup = base.set_index(["Store", "Date"])[new_cols]
    out = df.merge(lookup, left_on=["Store", "Date"], right_index=True, how="left")
    return out


def add_hist_dow_frozen_origin(df: pd.DataFrame, train_raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Frozen-origin mode: one value per (Store, DOW[, Promo]) / per Store, from history up to origin, broadcast."""
    base = train_raw[["Store", "Date", "Sales", "Customers", "Open", "Promo"]].copy()
    base = base[(base["Open"] == 1) & (base["Date"] <= origin)].copy()
    base["DayOfWeek"] = base["Date"].dt.dayofweek + 1
    base["Conversion"] = np.where(base["Customers"] > 0, base["Sales"] / base["Customers"], np.nan)

    dow = base.groupby(["Store", "DayOfWeek"], as_index=False).agg(
        HistDOWSalesMean=("Sales", "mean"), HistDOWCustomersMean=("Customers", "mean"))
    dow_promo = base.groupby(["Store", "DayOfWeek", "Promo"], as_index=False).agg(
        HistDOWPromoSalesMean=("Sales", "mean"), HistDOWPromoCustomersMean=("Customers", "mean"))
    conv = base.dropna(subset=["Conversion"]).groupby("Store", as_index=False).agg(HistConversionMean=("Conversion", "mean"))

    out = df.merge(dow, on=["Store", "DayOfWeek"], how="left", validate="many_to_one")
    out = out.merge(dow_promo, on=["Store", "DayOfWeek", "Promo"], how="left", validate="many_to_one")
    out = out.merge(conv, on="Store", how="left", validate="many_to_one")
    return out


def _renovation_missing_per_store(train_raw: pd.DataFrame) -> pd.Series:
    """Per store: True if it has zero rows in 2014-07-01..2014-12-31. Safe for any origin >= 2014-12-31
    (the window is already fully past), which the course's own flag formula always requires anyway."""
    in_window = train_raw[train_raw["Date"].between(RENOVATION_START, RENOVATION_END)]
    stores_with_data = set(in_window["Store"].unique())
    all_stores = train_raw["Store"].unique()
    return pd.Series({s: (s not in stores_with_data) for s in all_stores}, name="renovation_missing")


def add_renovation_flag_training(df: pd.DataFrame, train_raw: pd.DataFrame) -> pd.DataFrame:
    missing = _renovation_missing_per_store(train_raw)
    out = df.copy()
    is_missing = out["Store"].map(missing).fillna(False).to_numpy()
    after_floor = (out["Date"] >= RENOVATION_ORIGIN_FLOOR).to_numpy()
    flag = is_missing & after_floor
    out["WasClosedForRenovation2014"] = flag.astype("int8")
    out["DaysSinceRenovationReopen"] = np.where(flag, (out["Date"] - RENOVATION_ORIGIN_FLOOR).dt.days, 9999)
    return out


def add_renovation_flag_frozen_origin(df: pd.DataFrame, train_raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    missing = _renovation_missing_per_store(train_raw)
    out = df.copy()
    is_missing = out["Store"].map(missing).fillna(False).to_numpy()
    flag = is_missing & (origin >= RENOVATION_ORIGIN_FLOOR)
    out["WasClosedForRenovation2014"] = flag.astype("int8")
    days_since = (origin - RENOVATION_ORIGIN_FLOOR).days if origin >= RENOVATION_ORIGIN_FLOOR else 9999
    out["DaysSinceRenovationReopen"] = np.where(flag, days_since, 9999)
    return out


GAP_FEATURE_COLUMNS = [
    "HistDOWSalesMean", "HistDOWCustomersMean", "HistDOWPromoSalesMean", "HistDOWPromoCustomersMean",
    "HistConversionMean", "WasClosedForRenovation2014", "DaysSinceRenovationReopen",
]

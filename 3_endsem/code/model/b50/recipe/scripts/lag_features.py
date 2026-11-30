"""Target-aligned lags, rolling open-mean/median, and open-trend slope for real Rossmann data.

Adapted (not copied) from the course's read-only reference `code/src/eda_pipeline.py`
(`add_target_aligned_lags`, `historical_state`'s rolling windows, `_safe_slope`) onto the real
Store/Sales/Date/Open schema. Two modes, both leakage-safe:

- Training mode (origin=None): each row's own Date is its implicit cutoff. Lags (>=7 days) and
  rolling windows use a trailing window strictly BEFORE that row's own date (shift(1) on a daily
  per-store calendar), so nothing from the row's own day or later ever leaks in.
- Frozen-origin mode (origin=<cutoff date>): used for the holdout block and (later) the real test
  block, which must all share ONE known cutoff. Lags whose source date would fall after the origin
  are left NaN (not computed from "future" truth); rolling/trend stats are computed once per store
  as of the origin (inclusive) and broadcast to every row of that store in the block -- this mirrors
  eda_pipeline.historical_state/add_target_aligned_lags exactly, just on the real column names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = (7, 14, 28, 42, 364, 728)
ROLL_WINDOWS = (28, 90)


def _poly_constants(window: int) -> tuple[float, float, float]:
    """(sum_x, sum_x2, denom) for OLS slope of y on x=0..window-1, closed form, same for every window."""
    sum_x = window * (window - 1) / 2.0
    sum_x2 = (window - 1) * window * (2 * window - 1) / 6.0
    denom = window * sum_x2 - sum_x ** 2
    return sum_x, sum_x2, denom


def build_calendar(train_raw: pd.DataFrame) -> pd.DataFrame:
    """Full (Store, Date, Sales, Open) calendar, deduplicated and sorted -- the single source for lookups."""
    cal = train_raw[["Store", "Date", "Sales", "Open"]].drop_duplicates(["Store", "Date"]).sort_values(["Store", "Date"])
    return cal.reset_index(drop=True)


def add_target_lags(df: pd.DataFrame, cal: pd.DataFrame, origin: pd.Timestamp | None) -> pd.DataFrame:
    """New frame with Sales_Lag{7,14,28,42,364,728}D appended. Pure; cal and df are not mutated."""
    out = df.copy()
    lookup = cal.set_index(["Store", "Date"])["Sales"]
    for lag in LAG_DAYS:
        src_dates = out["Date"] - pd.Timedelta(days=lag)
        idx = pd.MultiIndex.from_arrays([out["Store"].to_numpy(), src_dates.to_numpy()])
        vals = lookup.reindex(idx).to_numpy()
        if origin is not None:
            vals = np.where(src_dates.to_numpy() <= np.datetime64(origin), vals, np.nan)
        out[f"Sales_Lag{lag}D"] = vals
    return out


def _rolling_mean_median(cal: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Per (Store, Date) trailing (shifted by 1 day) open-mean/median over each window, training-mode only."""
    full = cal.sort_values(["Store", "Date"]).reset_index(drop=True).copy()
    full["OpenSales"] = np.where(full["Open"] == 1, full["Sales"], np.nan)
    grouped = full.groupby("Store", sort=False)["OpenSales"]
    for window in windows:
        roll = grouped.rolling(window, min_periods=5)
        full[f"OpenMean{window}D"] = roll.mean().reset_index(level=0, drop=True).to_numpy()
        full[f"OpenMedian{window}D"] = roll.median().reset_index(level=0, drop=True).to_numpy()
    shift_cols = [f"OpenMean{w}D" for w in windows] + [f"OpenMedian{w}D" for w in windows]
    full[shift_cols] = full.groupby("Store", sort=False)[shift_cols].shift(1)
    return full[["Store", "Date", *shift_cols]]


def _rolling_slope(cal: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Per (Store, Date) trailing (shifted by 1 day) OLS slope of open sales vs. within-window open-day order."""
    open_only = cal.loc[cal["Open"] == 1, ["Store", "Date", "Sales"]].sort_values(["Store", "Date"]).reset_index(drop=True)
    open_only["pos"] = open_only.groupby("Store", sort=False).cumcount()
    open_only["iy"] = open_only["pos"] * open_only["Sales"]
    grp_y = open_only.groupby("Store", sort=False)["Sales"]
    grp_iy = open_only.groupby("Store", sort=False)["iy"]
    for window in windows:
        sum_x, _sum_x2, denom = _poly_constants(window)
        roll_y = grp_y.rolling(window, min_periods=window).sum().reset_index(level=0, drop=True).to_numpy()
        roll_iy = grp_iy.rolling(window, min_periods=window).sum().reset_index(level=0, drop=True).to_numpy()
        i_start = open_only["pos"].to_numpy() - window + 1
        sum_xy = roll_iy - i_start * roll_y
        slope = (window * sum_xy - sum_x * roll_y) / denom
        open_only[f"OpenTrend{window}D"] = slope
    shift_cols = [f"OpenTrend{w}D" for w in windows]
    open_only[shift_cols] = open_only.groupby("Store", sort=False)[shift_cols].shift(1)
    return open_only[["Store", "Date", *shift_cols]]


def add_rolling_training(df: pd.DataFrame, cal: pd.DataFrame, windows: tuple[int, ...] = ROLL_WINDOWS) -> pd.DataFrame:
    """Training mode: merge per-row trailing (shift-1) rolling mean/median/slope onto df by (Store, Date)."""
    means = _rolling_mean_median(cal, windows)
    slopes = _rolling_slope(cal, windows)
    out = df.merge(means, on=["Store", "Date"], how="left", validate="many_to_one")
    out = out.merge(slopes, on=["Store", "Date"], how="left", validate="many_to_one")
    return out


def add_rolling_frozen_origin(df: pd.DataFrame, cal: pd.DataFrame, origin: pd.Timestamp,
                              windows: tuple[int, ...] = ROLL_WINDOWS) -> pd.DataFrame:
    """Frozen-origin mode: one stat per store as of `origin` (inclusive), broadcast to every row of df."""
    history = cal.loc[cal["Date"].le(origin)].copy()
    history["OpenSales"] = np.where(history["Open"] == 1, history["Sales"], np.nan)
    rows = []
    for store, group in history.groupby("Store", sort=True):
        row: dict[str, object] = {"Store": int(store)}
        for window in windows:
            recent = group.loc[group["Date"].gt(origin - pd.Timedelta(days=window)), "OpenSales"]
            row[f"OpenMean{window}D"] = float(recent.mean()) if recent.notna().any() else np.nan
            row[f"OpenMedian{window}D"] = float(recent.median()) if recent.notna().any() else np.nan
            open_vals = recent.dropna().to_numpy(dtype=float)
            if len(open_vals) >= 2:
                x = np.arange(len(open_vals), dtype=float)
                row[f"OpenTrend{window}D"] = float(np.polyfit(x, open_vals, 1)[0])
            else:
                row[f"OpenTrend{window}D"] = np.nan
        rows.append(row)
    state = pd.DataFrame(rows)
    return df.merge(state, on="Store", how="left", validate="many_to_one")


NEW_FEATURE_COLUMNS = (
    [f"Sales_Lag{lag}D" for lag in LAG_DAYS]
    + [f"OpenMean{w}D" for w in ROLL_WINDOWS]
    + [f"OpenMedian{w}D" for w in ROLL_WINDOWS]
    + [f"OpenTrend{w}D" for w in ROLL_WINDOWS]
)

"""Schedule run-length / "day-counter" features (deprioritized #3 from the gap analysis), adapted from the
course's `eda_pipeline._schedule_features_for_group` / `add_schedule_features` (read-only reference).

Design note: Open/Promo/SchoolHoliday/StateHoliday are schedule covariates the real competition provides in
advance for the ENTIRE 48-day test horizon (business-planned promo/holiday calendars), not the sales target --
exactly what the course's own `_visible_future_schedule_features` relies on ("forward schedule features may
inspect only the supplied window"). So unlike Sales-derived features, these can legitimately be computed from
the full real calendar (train.csv alone already covers both the training period and our holdout block) without
an origin-gate: no target leakage, because nothing here touches Sales. Simplified vs. the course version: no
explicit right-censoring bookkeeping (the calendar gap only affects 180 stores' 2014H2 window, already flagged
separately by `gap_features.add_renovation_flag_*`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCHEDULE_COLUMNS = (("Open", "Open"), ("Promo", "Promo"), ("SchoolHoliday", "SchoolHol"), ("IsHoliday", "Holiday"))


def _runlength_block(df: pd.DataFrame, col: str) -> pd.DataFrame:
    changed = (df[col].ne(df[col].shift())) | (df["Store"].ne(df["Store"].shift()))
    block_id = changed.cumsum()
    streak_day = df.groupby(block_id).cumcount() + 1
    return streak_day


def add_schedule_runlength(train_raw: pd.DataFrame) -> pd.DataFrame:
    """One (Store, Date) -> run-length feature table built from the full real calendar."""
    df = train_raw[["Store", "Date", "Open", "Promo", "SchoolHoliday", "StateHoliday"]].copy()
    df["StateHoliday"] = df["StateHoliday"].astype(str).replace({"nan": "0"})
    df["IsHoliday"] = (df["StateHoliday"] != "0").astype(int)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    out = df[["Store", "Date"]].copy()
    for col, prefix in SCHEDULE_COLUMNS:
        g = df.groupby("Store")[col]
        out[f"{prefix}_Yesterday"] = g.shift(1)
        out[f"{prefix}_Tomorrow"] = g.shift(-1)
        out[f"{prefix}_StreakDay"] = _runlength_block(df, col)

        event_date = df["Date"].where(df[col].eq(1))
        prev_event = event_date.groupby(df["Store"]).ffill()
        next_event = event_date.groupby(df["Store"]).bfill()
        out[f"{prefix}_DaysSinceActive"] = (df["Date"] - prev_event).dt.days
        out[f"{prefix}_DaysUntilActive"] = (next_event - df["Date"]).dt.days

        zero_date = df["Date"].where(df[col].eq(0))
        prev_zero = zero_date.groupby(df["Store"]).ffill()
        next_zero = zero_date.groupby(df["Store"]).bfill()
        out[f"{prefix}_DaysSinceInactive"] = (df["Date"] - prev_zero).dt.days
        out[f"{prefix}_DaysUntilInactive"] = (next_zero - df["Date"]).dt.days

        if prefix == "Open":
            out["DayBeforeClosed"] = (out["Open_DaysUntilInactive"] == 1).astype("int8")
            out["DayAfterClosed"] = (out["Open_DaysSinceInactive"] == 1).astype("int8")
    return out


SCHEDULE_FEATURE_COLUMNS = []
for _prefix in ("Open", "Promo", "SchoolHol", "Holiday"):
    SCHEDULE_FEATURE_COLUMNS += [
        f"{_prefix}_Yesterday", f"{_prefix}_Tomorrow", f"{_prefix}_StreakDay",
        f"{_prefix}_DaysSinceActive", f"{_prefix}_DaysUntilActive",
        f"{_prefix}_DaysSinceInactive", f"{_prefix}_DaysUntilInactive",
    ]
SCHEDULE_FEATURE_COLUMNS += ["DayBeforeClosed", "DayAfterClosed"]

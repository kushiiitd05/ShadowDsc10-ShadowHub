"""Winner-style features for round 12, built separately for each forecast origin.

They follow mechanisms in Gert Jacobusse's official write-up (Rossmann_nr1_doc.pdf) that our LightGBM models lack. They
are our own versions, not his code. Every sales or customer value uses rows up to the origin only. For the days being
forecast, only columns known in advance are read: store, date, weekday, promotion and both holiday flags.

Features (19)
  W12_Half, W12_HalfMedian     log sales for the same store, weekday and promotion over the last 182 days: the mean
                               (pulled towards the store's overall mean) and the median (or that overall mean if none)
  W12_School365, W12_School730 mean log sales for the same store, weekday, promotion and school-holiday status, pulled
                               towards the mean without the school-holiday split over the same 365 or 730 days
  W12_SchoolLift               the store's mean residual on school-holiday days minus other days over the last 730
                               days, pulled towards zero (residuals use round 9's definition)
  W12_Ridge91, W12_Trend91     a per-store ridge fit of log sales on time, weekday and promotion over the last 91 days:
                               its forecast and its time slope
  W12_<store average> (8)      round 7's store averages, including sales per customer and the promotion, holiday and
                               Saturday shares of sales
  W12_Holiday/School Back7/Next7 (4)  share of days in the last seven rows (including today) and the next seven that
                               are public or school holidays
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import round3 as r3
import round7_nn as r7
import round9_features as rf

PREFIX = "W12_"
QUERY_COLUMNS = [*rf.QUERY_COLUMNS, "SchoolHoliday"]
GROUP = ["Store", "DayOfWeek", "Promo"]
SHRINK = 10.0
LIFT_SHRINK = 20.0
RIDGE_DAYS = 91
RIDGE_ALPHA = 1.0
RIDGE_MIN_ROWS = 30
STORE_AVERAGES = ("SalesPerDay", "CustomersPerDay", "SalesPerCustomer", "PromoShare", "HolidayShare",
                  "SaturdayShare", "OpenRatio", "SchoolHolidayRatio")
CALENDAR = ("HolidayBack7", "HolidayNext7", "SchoolBack7", "SchoolNext7")
WINNER_COLUMNS = tuple(PREFIX + name for name in (
    "Half", "HalfMedian", "School365", "School730", "SchoolLift", "Ridge91", "Trend91", *STORE_AVERAGES, *CALENDAR))


def query_rows(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """The forecast days' known-in-advance columns; sales, customers and opening status are never passed on."""
    ahead = (raw["Date"] > origin) & (raw["Date"] <= origin + pd.Timedelta(days=r3.HORIZON))
    return raw.loc[ahead, QUERY_COLUMNS].reset_index(drop=True)


def open_history(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    past = raw.loc[(raw["Date"] <= origin) & raw["Open"].eq(1) & raw["Sales"].gt(0), [*QUERY_COLUMNS, "Sales"]]
    logs = past.assign(LogSales=np.log(past["Sales"].astype(float))).drop(columns="Sales")
    return logs.assign(Residual=logs["LogSales"] - logs.groupby(GROUP)["LogSales"].transform("median"))


def recent(history: pd.DataFrame, origin: pd.Timestamp, days: int) -> pd.DataFrame:
    return history[history["Date"] > origin - pd.Timedelta(days=days)]


def shrunk_mean(part: pd.DataFrame, query: pd.DataFrame, keys: list[str], prior: np.ndarray) -> np.ndarray:
    """Group mean of log sales for each query row, pulled towards `prior` when the group has few days."""
    stats = part.groupby(keys)["LogSales"].agg(["mean", "size"]).reset_index()
    merged = query[keys].merge(stats, on=keys, how="left", validate="many_to_one")
    count = merged["size"].fillna(0.0).to_numpy(float)
    return (count * merged["mean"].fillna(0.0).to_numpy(float) + SHRINK * prior) / (count + SHRINK)


def school_lift(history: pd.DataFrame) -> pd.Series:
    grouped = history.groupby(["Store", "SchoolHoliday"])["Residual"]
    means = grouped.mean().unstack().reindex(columns=[0, 1])
    days = grouped.size().unstack().reindex(columns=[0, 1])[1].fillna(0.0)
    return ((means[1] - means[0]) * days / (days + LIFT_SHRINK)).fillna(0.0)


def ridge_design(frame: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    time = (frame["Date"] - origin).dt.days.to_numpy(float) / RIDGE_DAYS
    weekdays = frame["DayOfWeek"].to_numpy()[:, None] == np.arange(2, 8)[None, :]
    return np.column_stack([time, weekdays.astype(float), frame["Promo"].to_numpy(float)])


def quarter_ridge(history: pd.DataFrame, query: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Forecast and time slope of a per-store ridge fit with an unpenalised intercept; missing with too few days."""
    past = {store: part for store, part in recent(history, origin, RIDGE_DAYS).groupby("Store")}
    parts = []
    for store, rows in query.groupby("Store"):
        fit = past.get(store)
        if fit is None or len(fit) < RIDGE_MIN_ROWS:
            continue
        design, target = ridge_design(fit, origin), fit["LogSales"].to_numpy(float)
        centre, level = design.mean(axis=0), target.mean()
        centred = design - centre
        weights = np.linalg.solve(centred.T @ centred + RIDGE_ALPHA * np.eye(centred.shape[1]),
                                  centred.T @ (target - level))
        forecast = level + (ridge_design(rows, origin) - centre) @ weights
        parts.append(pd.DataFrame({"Ridge91": forecast, "Trend91": weights[0]}, index=rows.index))
    empty = pd.DataFrame({"Ridge91": [], "Trend91": []}, dtype=float)
    return (pd.concat(parts) if parts else empty).reindex(query.index)


def calendar_counts(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Holiday shares around each date, using the holiday calendar only as far as the end of the forecast."""
    known = raw.loc[raw["Date"] <= origin + pd.Timedelta(days=r3.HORIZON), QUERY_COLUMNS]
    cal = r7.sorted_calendar(known)
    holiday_back, holiday_next = r7.week_counts(cal, cal["IsHoliday"].eq(1))
    school_back, school_next = r7.week_counts(cal, cal["SchoolHoliday"].eq(1))
    return cal[r3.KEYS].assign(HolidayBack7=holiday_back, HolidayNext7=holiday_next, SchoolBack7=school_back,
                               SchoolNext7=school_next)


def build_winner(raw: pd.DataFrame, query: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """All 19 features for `query`, whose rows must be dated after the origin. Row order is kept."""
    if not query["Date"].gt(origin).all() or query.duplicated(r3.KEYS).any():
        raise ValueError("forecast days must be unique and later than the origin")
    frame = query[QUERY_COLUMNS].reset_index(drop=True)
    history = open_history(raw, origin)
    overall = frame["Store"].map(history.groupby("Store")["LogSales"].mean()).fillna(history["LogSales"].mean())
    prior = overall.to_numpy(float)
    half = recent(history, origin, 182)
    medians = half.groupby(GROUP)["LogSales"].median().rename("HalfMedian").reset_index()
    half_median = frame[GROUP].merge(medians, on=GROUP, how="left", validate="many_to_one")["HalfMedian"]
    school = {}
    for days in (365, 730):
        part = recent(history, origin, days)
        unsplit = shrunk_mean(part, frame, GROUP, prior)
        school[f"School{days}"] = shrunk_mean(part, frame, [*GROUP, "SchoolHoliday"], unsplit)
    lift = school_lift(recent(history, origin, 730))
    averages = r7.store_averages(r7.sorted_calendar(raw[raw["Date"] <= origin]))
    if tuple(averages.columns) != STORE_AVERAGES:
        raise ValueError("round 7's store averages have changed")
    result = frame.assign(Half=shrunk_mean(half, frame, GROUP, prior),
                          HalfMedian=half_median.fillna(overall).to_numpy(float), **school,
                          SchoolLift=frame["Store"].map(lift).fillna(0.0))
    result = pd.concat([result, quarter_ridge(history, frame, origin)], axis=1)
    result = result.merge(averages, left_on="Store", right_index=True, how="left", validate="many_to_one")
    result = result.merge(calendar_counts(raw, origin), on=r3.KEYS, how="left", validate="one_to_one")
    if len(result) != len(frame) or not result[r3.KEYS].equals(frame[r3.KEYS]):
        raise ValueError("building the features changed the rows")
    names = [name.removeprefix(PREFIX) for name in WINNER_COLUMNS]
    result = result.assign(Horizon=(result["Date"] - origin).dt.days).rename(columns=lambda c: PREFIX + c
                                                                              if c in names else c)
    columns = ["Horizon", *WINNER_COLUMNS]
    return result[[*r3.KEYS, *columns]].astype({c: "float32" for c in columns})


def self_test(raw: pd.DataFrame) -> None:
    """Future sales, customers and opening days must never change a feature; past sales must. Check the ridge fit."""
    for text in ("2013-09-01", "2014-07-31", "2015-04-26"):
        origin = pd.Timestamp(text)
        future = raw["Date"] > origin
        poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17),
                              Customers=raw["Customers"].where(~future, raw["Customers"] * 2 + 5),
                              Open=raw["Open"].where(~future, 1 - raw["Open"]))
        past = raw.assign(Sales=raw["Sales"].where(future | raw["Date"].le(origin - pd.Timedelta(days=28)),
                                                   raw["Sales"] * 2))
        clean, dirty, changed = (build_winner(r, query_rows(r, origin), origin) for r in (raw, poisoned, past))
        if not clean.equals(dirty) or clean.equals(changed):
            raise AssertionError(f"{text}: the leak test failed")
        if not clean[r3.KEYS].equals(query_rows(raw, origin)[r3.KEYS]):
            raise AssertionError(f"{text}: the row order changed")
        values = clean[list(WINNER_COLUMNS)]
        if np.isinf(values.to_numpy()).any() or values.isna().mean().max() > 0.25:
            raise AssertionError(f"{text}: invalid or mostly missing values")
        print(f"{text}: rows {len(clean)}, largest missing share {values.isna().mean().max():.3f}", flush=True)
    origin = pd.Timestamp("2014-06-01")
    days = pd.date_range(origin - pd.Timedelta(days=RIDGE_DAYS - 1), origin + pd.Timedelta(days=7))
    demo = pd.DataFrame({"Store": 1, "Date": days, "DayOfWeek": days.dayofweek + 1, "Promo": 0})
    demo = demo.assign(LogSales=8.0 + 0.5 * (demo["Date"] - origin).dt.days / RIDGE_DAYS)
    is_past = demo["Date"] <= origin
    fitted = quarter_ridge(demo[is_past], demo[~is_past], origin)
    if not 0.35 < fitted["Trend91"].iloc[0] < 0.5 or not np.allclose(fitted["Ridge91"], demo.loc[~is_past, "LogSales"],
                                                                     atol=0.08):
        raise AssertionError("the ridge fit is wrong")
    print("FEATURE SELF TEST PASSED", flush=True)

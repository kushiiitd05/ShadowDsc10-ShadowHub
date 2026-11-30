"""Rolling, growth and special-day features for round 9, built separately for each forecast origin.

Every sales-based value uses only open days with positive sales up to the origin. For the days being forecast, only
columns known in advance are read: store, date, weekday, promotion and public holiday. A day's residual is its log
sales minus the store's usual log sales for the same weekday and promotion. "Usual" is the median up to the origin, so
a few extreme days barely change it.

Growth features (10)
  Level14/28/56       the store's mean residual over the last 14, 28 or 56 days
  StoreYoY28/56/182   the store's mean residual over the last N days minus the same days 364 days earlier
  StateYoY56          the median StoreYoY56 of the stores in the same state
  PromoLift90         weekday log sales with a promotion minus without one, over the last 90 days
  Season364           the store's mean residual in the 7 days centred 364 days before the forecast day
  ExpectedLog364      usual log sales + Season364 + StoreYoY56 (or StateYoY56 when the store has none)
Event features (4)
  RoseMondayOffset    days from Rose Monday (48 days before Easter Sunday), from -7 to 7, otherwise missing
  EasterOffset        days from Easter Sunday, from -14 to 14, otherwise missing
  CarnivalPast        on Carnival Thursday, Rose Monday and Shrove Tuesday: the store's mean residual on the same
                      Carnival day in earlier years, or its state's mean when the store has none
  HolidayPast         on public holidays: the store's mean residual on earlier open public holidays, or its state's
                      mean when the store has none
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import round3 as r3

GROWTH_COLUMNS = ("Level14", "Level28", "Level56", "StoreYoY28", "StoreYoY56", "StoreYoY182", "StateYoY56",
                  "PromoLift90", "Season364", "ExpectedLog364")
EVENT_COLUMNS = ("RoseMondayOffset", "EasterOffset", "CarnivalPast", "HolidayPast")
ROSE_MONDAY_BEFORE_EASTER = 48
CARNIVAL_DAYS = (-4, 0, 1)
YEAR_DAYS = 364
USUAL_KEYS = ["Store", "DayOfWeek", "Promo"]
QUERY_COLUMNS = ["Store", "Date", "DayOfWeek", "Promo", "StateHoliday"]


def easter_sunday(year: int) -> pd.Timestamp:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, (b, c) = year % 19, divmod(year, 100)
    (d, e), f = divmod(b, 4), (b + 8) // 25
    h = (19 * a + b - d - (b - f + 1) // 3 + 15) % 30
    i, k = divmod(c, 4)
    weekday = (32 + 2 * e + 2 * i - h - k) % 7
    month, day = divmod(h + weekday - 7 * ((a + 11 * h + 22 * weekday) // 451) + 114, 31)
    return pd.Timestamp(year, month, day + 1)


def easter_offset(dates: pd.Series, shift: int = 0) -> pd.Series:
    """Days from the date `shift` days after Easter Sunday of the same year."""
    anchors = {year: easter_sunday(int(year)) + pd.Timedelta(days=shift) for year in dates.dt.year.unique()}
    return (dates - dates.dt.year.map(anchors)).dt.days


def rose_monday_offset(dates: pd.Series) -> pd.Series:
    return easter_offset(dates, -ROSE_MONDAY_BEFORE_EASTER)


def open_history(raw: pd.DataFrame, states: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Open days with sales up to the origin, with log sales, residuals and states."""
    past = raw.loc[(raw["Date"] <= origin) & raw["Open"].eq(1) & raw["Sales"].gt(0), [*QUERY_COLUMNS, "Sales"]]
    logs = past.assign(LogSales=np.log(past["Sales"].astype(float))).drop(columns="Sales")
    usual = logs.groupby(USUAL_KEYS)["LogSales"].transform("median")
    return logs.assign(Residual=logs["LogSales"] - usual).merge(
        states[["Store", "State"]], on="Store", how="left", validate="many_to_one")


def recent_mean(history: pd.DataFrame, origin: pd.Timestamp, days: int, lag: int = 0) -> pd.Series:
    """Mean residual per store over `days` days ending `lag` days before the origin; missing if too few days."""
    end = origin - pd.Timedelta(days=lag)
    part = history[(history["Date"] > end - pd.Timedelta(days=days)) & (history["Date"] <= end)]
    grouped = part.groupby("Store")["Residual"]
    return grouped.mean().where(grouped.size() >= days // 4)


def promo_lift(history: pd.DataFrame, origin: pd.Timestamp, days: int = 90, minimum: int = 8) -> pd.Series:
    part = history[(history["Date"] > origin - pd.Timedelta(days=days)) & history["DayOfWeek"].le(5)]
    grouped = part.groupby(["Store", "Promo"])["LogSales"]
    means = grouped.mean().where(grouped.size() >= minimum).unstack().reindex(columns=[0, 1])
    return means[1] - means[0]


def store_table(history: pd.DataFrame, states: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """One row per store with every feature that does not depend on the forecast day."""
    levels = {f"Level{days}": recent_mean(history, origin, days) for days in (14, 28, 56)}
    growth = {f"StoreYoY{days}": recent_mean(history, origin, days) - recent_mean(history, origin, days, YEAR_DAYS)
              for days in (28, 56, 182)}
    table = pd.DataFrame({**levels, **growth, "PromoLift90": promo_lift(history, origin)})
    table = table.reindex(states["Store"]).rename_axis("Store").reset_index()
    table = table.merge(states[["Store", "State"]], on="Store", how="left", validate="one_to_one")
    return table.assign(StateYoY56=table.groupby("State")["StoreYoY56"].transform("median"))


def seasonal_residual(query: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    """Mean residual over the available days among the seven centred 364 days before each query date."""
    lookup = history[["Store", "Date", "Residual"]]
    columns = [query[["Store"]].assign(Date=query["Date"] - pd.Timedelta(days=YEAR_DAYS + shift))
               .merge(lookup, on=["Store", "Date"], how="left", validate="many_to_one")["Residual"].to_numpy()
               for shift in range(-3, 4)]
    return pd.DataFrame(np.column_stack(columns)).mean(axis=1).to_numpy()


def past_mean(query: pd.DataFrame, events: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Mean past residual for each store and `keys`, or the state's mean when the store has none."""
    store = query.merge(events.groupby(["Store", *keys])["Residual"].mean().rename("Value").reset_index(),
                        on=["Store", *keys], how="left", validate="many_to_one")["Value"]
    state = query.merge(events.groupby(["State", *keys])["Residual"].mean().rename("Value").reset_index(),
                        on=["State", *keys], how="left", validate="many_to_one")["Value"]
    return pd.Series(store.fillna(state).to_numpy(), index=query.index)


def build_extra(raw: pd.DataFrame, query: pd.DataFrame, states: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """All features for `query`, whose rows must be dated after the origin. Row order is kept."""
    if not query["Date"].gt(origin).all() or query.duplicated(r3.KEYS).any():
        raise ValueError("forecast days must be unique and later than the origin")
    history = open_history(raw, states, origin)
    stores = store_table(history, states, origin)
    frame = query[QUERY_COLUMNS].reset_index(drop=True).merge(stores, on="Store", how="left", validate="many_to_one")
    usual = history.groupby(USUAL_KEYS)["LogSales"].median().rename("Usual").reset_index()
    frame = frame.merge(usual, on=USUAL_KEYS, how="left", validate="many_to_one")
    season = seasonal_residual(frame, history)
    growth = frame["StoreYoY56"].fillna(frame["StateYoY56"])
    rose, easter = rose_monday_offset(frame["Date"]), easter_offset(frame["Date"])

    carnival_history = history.assign(CarnivalDay=rose_monday_offset(history["Date"]))
    carnival_history = carnival_history[carnival_history["CarnivalDay"].isin(CARNIVAL_DAYS)]
    carnival = past_mean(frame.assign(CarnivalDay=rose), carnival_history, ["CarnivalDay"])
    holiday_history = history[history["StateHoliday"] != "0"]
    holiday = past_mean(frame, holiday_history, [])

    result = frame.assign(
        Season364=season, ExpectedLog364=frame["Usual"] + season + growth,
        RoseMondayOffset=rose.where(rose.abs() <= 7), EasterOffset=easter.where(easter.abs() <= 14),
        CarnivalPast=carnival.where(rose.isin(CARNIVAL_DAYS)),
        HolidayPast=holiday.where(frame["StateHoliday"] != "0"),
        Horizon=(frame["Date"] - origin).dt.days)
    columns = ["Horizon", *GROWTH_COLUMNS, *EVENT_COLUMNS]
    return result[[*r3.KEYS, *columns]].astype({c: "float32" for c in columns})


def query_rows(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """The forecast days' known-in-advance columns; sales and customers are never passed on."""
    ahead = (raw["Date"] > origin) & (raw["Date"] <= origin + pd.Timedelta(days=r3.HORIZON))
    return raw.loc[ahead, QUERY_COLUMNS].reset_index(drop=True)


def self_test(raw: pd.DataFrame, states: pd.DataFrame) -> None:
    """Check known dates, that future sales never change a feature, and that past sales do."""
    known = {2013: "2013-03-31", 2014: "2014-04-20", 2015: "2015-04-05"}
    if any(easter_sunday(year) != pd.Timestamp(day) for year, day in known.items()):
        raise AssertionError("Easter dates are wrong")
    rose = rose_monday_offset(pd.Series(pd.to_datetime(["2014-03-03", "2015-02-16", "2015-02-12"])))
    if rose.tolist() != [0, 0, -4]:
        raise AssertionError("Rose Monday dates are wrong")
    features = [*GROWTH_COLUMNS, *EVENT_COLUMNS]
    for text in ("2014-07-31", "2015-01-20", "2015-04-26"):
        origin = pd.Timestamp(text)
        future = raw["Date"] > origin
        poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17),
                              Open=raw["Open"].where(~future, 1 - raw["Open"]))
        past = raw.assign(Sales=raw["Sales"].where(future | raw["Date"].le(origin - pd.Timedelta(days=28)),
                                                   raw["Sales"] * 2))
        clean, dirty, changed = (build_extra(r, query_rows(r, origin), states, origin) for r in (raw, poisoned, past))
        if not clean.equals(dirty):
            raise AssertionError(f"{text}: future sales or opening days changed a feature")
        if clean.equals(changed):
            raise AssertionError(f"{text}: past sales did not change any feature")
        if clean[features].isin([np.inf, -np.inf]).any().any() or clean["Level28"].isna().mean() > 0.2:
            raise AssertionError(f"{text}: invalid or mostly missing values")
        print(f"{text}: rows {len(clean)}, filled share",
              clean[features].notna().mean().round(2).to_dict(), flush=True)
    print("FEATURE SELF TEST PASSED", flush=True)

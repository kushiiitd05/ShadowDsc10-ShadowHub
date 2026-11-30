"""Compact, origin-frozen Rossmann conditional-history and ridge features.

Python 3.8 compatible. No frame targets are read. History is physically truncated
before computing target-derived statistics. This is a winner-inspired ablation,
not an exact reimplementation or a claim of improved forecasting performance.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


WINDOWS = (90, 365, 730)
SHRINKAGE = 10.0
RIDGE_ALPHA = 10.0
RIDGE_WINDOW_DAYS = 365
RIDGE_MIN_ROWS = 14
CONDITIONAL_COLUMNS = [
    "WinnerCond{}D{}".format(window, statistic)
    for window in WINDOWS
    for statistic in ("SalesMean", "SalesMedian", "SalesCount", "CustomersMean")
] + ["WinnerCondSalesMean90To365", "WinnerCondSalesMean365To730"]
RIDGE_COLUMNS = ["WinnerRidgeLogForecast", "WinnerRidgeLogTrendPerYear",
                 "WinnerRidgeResidualVariance", "WinnerRidgeHistoryCount"]
NEW_COLUMNS = CONDITIONAL_COLUMNS + RIDGE_COLUMNS


def _number(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _ridge_design(frame, origin):
    dates = pd.to_datetime(frame["Date"])
    time_years = (dates - origin).dt.total_seconds().to_numpy() / (365.25 * 86400.0)
    phase = ((dates - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
             / (365.2425 * 86400.0)) * (2.0 * np.pi)
    dow = dates.dt.dayofweek.to_numpy()
    dummy = (dow[:, None] == np.arange(1, 7)[None, :]).astype(float)
    promo = _number(frame["Promo"]).fillna(0).to_numpy(dtype=float)
    school = _number(frame["SchoolHoliday"]).fillna(0).to_numpy(dtype=float)
    return np.column_stack((time_years, np.sin(phase), np.cos(phase), dummy,
                            promo, school, dummy * promo[:, None]))


def add_winner_features(frame, raw, origin, store=None):
    """Return Store/Date plus 18 new columns, in the supplied frame row order.

    `frame` supplies Store/Date/Promo/SchoolHoliday only. `raw` supplies past
    Store/Date/Sales/Customers/Promo/SchoolHoliday and optionally Open. `store`
    is accepted for harness compatibility and is unused. Every frame Date must
    be strictly after origin. Calendar windows include origin and exclude
    origin-window_days. Cold stores use past global priors; absent global
    history produces NaN estimates and zero counts, never future imputation.
    """
    origin = pd.Timestamp(origin)
    frame_required = {"Store", "Date", "Promo", "SchoolHoliday"}
    raw_required = frame_required | {"Sales", "Customers"}
    if not frame_required.issubset(frame.columns):
        raise ValueError("Frame missing: {}".format(sorted(frame_required - set(frame.columns))))
    if not raw_required.issubset(raw.columns):
        raise ValueError("History missing: {}".format(sorted(raw_required - set(raw.columns))))
    query = frame[["Store", "Date", "Promo", "SchoolHoliday"]].copy().reset_index(drop=True)
    query["Date"] = pd.to_datetime(query["Date"])
    if query[["Store", "Date"]].isna().any().any() or query.duplicated(["Store", "Date"]).any():
        raise ValueError("Frame Store/Date keys must be unique and nonmissing")
    if not query["Date"].gt(origin).all():
        raise ValueError("Every requested target must be strictly after the forecast origin")
    # Select dates first; future Sales/Customers are never inspected or converted.
    history_dates = pd.to_datetime(raw["Date"])
    columns = ["Store", "Date", "Sales", "Customers", "Promo", "SchoolHoliday"]
    if "Open" in raw.columns:
        columns.append("Open")
    history = raw.loc[history_dates.le(origin), columns].copy()
    history["Date"] = pd.to_datetime(history["Date"])
    if history.duplicated(["Store", "Date"]).any():
        raise ValueError("Past Store/Date history must be unique")
    history["Sales"] = _number(history["Sales"])
    history["Customers"] = _number(history["Customers"])
    keep = history["Sales"].gt(0)
    if "Open" in history.columns:
        keep &= history["Open"].eq(1)
    history = history.loc[keep].copy()
    history.loc[~history["Customers"].gt(0), "Customers"] = np.nan
    history["Promo"] = _number(history["Promo"]).fillna(0)
    query["Promo"] = _number(query["Promo"]).fillna(0)
    history["_DOW"] = history["Date"].dt.dayofweek
    query["_DOW"] = query["Date"].dt.dayofweek
    out = query[["Store", "Date"]].copy()

    priors = history.groupby("Store").agg(
        SalesMean=("Sales", "mean"), SalesMedian=("Sales", "median"),
        CustomersMean=("Customers", "mean"))
    global_priors = {"SalesMean": history["Sales"].mean(),
                     "SalesMedian": history["Sales"].median(),
                     "CustomersMean": history["Customers"].mean()}
    mapped_priors = {}
    for name in global_priors:
        mapped_priors[name] = query["Store"].map(priors[name]).fillna(global_priors[name])
    keys = ["Store", "_DOW", "Promo"]
    for window in WINDOWS:
        recent = history.loc[history["Date"].gt(origin - pd.Timedelta(days=window))]
        aggregates = recent.groupby(keys).agg(
            SalesMean=("Sales", "mean"), SalesMedian=("Sales", "median"),
            SalesCount=("Sales", "count"), CustomersMean=("Customers", "mean"),
            CustomersCount=("Customers", "count"))
        matched = query[keys].merge(aggregates, on=keys, how="left", validate="many_to_one")
        sales_count = matched["SalesCount"].fillna(0).to_numpy(dtype=float)
        customer_count = matched["CustomersCount"].fillna(0).to_numpy(dtype=float)
        for name in ("SalesMean", "SalesMedian", "CustomersMean"):
            count = customer_count if name == "CustomersMean" else sales_count
            prior = mapped_priors[name].to_numpy(dtype=float)
            observed = matched[name].to_numpy(dtype=float)
            observed = np.where(np.isfinite(observed), observed, prior)
            out["WinnerCond{}D{}".format(window, name)] = (
                count * observed + SHRINKAGE * prior) / (count + SHRINKAGE)
        out["WinnerCond{}DSalesCount".format(window)] = sales_count
    for numerator, denominator in ((90, 365), (365, 730)):
        top = out["WinnerCond{}DSalesMean".format(numerator)]
        bottom = out["WinnerCond{}DSalesMean".format(denominator)]
        out["WinnerCondSalesMean{}To{}".format(numerator, denominator)] = (
            top / bottom.where(bottom.gt(0)))

    ridge_history = history.loc[history["Date"].gt(origin - pd.Timedelta(days=RIDGE_WINDOW_DAYS))]
    ridge_groups = {key: group for key, group in ridge_history.groupby("Store", sort=False)}
    fallback_log = query["Store"].map(
        history.assign(_LogSales=np.log1p(history["Sales"]))
        .groupby("Store")["_LogSales"].mean())
    global_log = np.log1p(history["Sales"]).mean()
    out["WinnerRidgeLogForecast"] = fallback_log.fillna(global_log)
    out["WinnerRidgeLogTrendPerYear"] = 0.0
    out["WinnerRidgeResidualVariance"] = np.nan
    out["WinnerRidgeHistoryCount"] = 0.0
    for key, indices in query.groupby("Store", sort=False).groups.items():
        past = ridge_groups.get(key)
        if past is None or past.empty:
            continue
        idx = np.asarray(indices, dtype=int)
        target = np.log1p(past["Sales"].to_numpy(dtype=float))
        out.loc[idx, "WinnerRidgeHistoryCount"] = len(past)
        if len(past) < RIDGE_MIN_ROWS:
            out.loc[idx, "WinnerRidgeLogForecast"] = target.mean()
            out.loc[idx, "WinnerRidgeResidualVariance"] = target.var()
            continue
        design = _ridge_design(past, origin)
        model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True, solver="cholesky")
        model.fit(design, target)
        out.loc[idx, "WinnerRidgeLogForecast"] = model.predict(_ridge_design(query.loc[idx], origin))
        out.loc[idx, "WinnerRidgeLogTrendPerYear"] = model.coef_[0]
        out.loc[idx, "WinnerRidgeResidualVariance"] = np.mean(np.square(target - model.predict(design)))
    return out[["Store", "Date"] + NEW_COLUMNS]

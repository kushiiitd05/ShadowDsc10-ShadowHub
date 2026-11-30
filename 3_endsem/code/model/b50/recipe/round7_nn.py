"""Rossmann round 7: an entity-embedding residual network, tested alone and blended with the round 3 LightGBM winner.

Independent implementation. The idea of embeddings, static store averages, two residual blocks and an absolute-error
loss on scaled log sales follows the method described by github.com/qclijun/rossmann-kaggle-udacity, which builds on
Guo & Berkhahn (arXiv:1604.06737). No code or predictions from those projects are used.

Unlike the public recipe, every fitted value (store averages, their scaling and the target range) uses only rows up to
each window's origin. There are no sales lags. Schedule features see the calendar only up to the end of the window.
Weather, and Trends in `nn_trends`, are REALISED (hindsight). Development data stops at 2015-06-13.
Predictions are multiplied by round 6's fixed 0.985 for log-target models; it is not tuned.

Rules fixed before any result (NN weight 0.3 in log space, six networks with six `full` LightGBM models, compared with
those six `full` models alone). TEST-LIKE rows are the real test's 856 stores, excluding rows within 14 days of a
closure of 5 or more days. An arm passes only if:
- its mean test-like gain is >= 0.0015, at least 4 of 6 windows improve, and both summer windows improve;
- its mean gain over round 6's two newest windows is positive (they are no longer unseen once round 6 is scored);
- each of three member pairs has a positive mean gain, and the mean all-store score does not get worse.
If both arms pass, use `nn` unless `nn_trends` has a mean test-like gain at least 0.0005 larger.
The networks alone and a 0.5 weight are reported as diagnostics only and can never pass.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round6 as r6

WINDOWS = r6.WINDOWS
NETS = (1, 2, 3, 4, 5, 6)
ARMS = {"nn": False, "nn_trends": True}
NN_WEIGHT = 0.3
DIAGNOSTIC_WEIGHTS = {"nn_weight_0.5": 0.5, "nn_alone": 1.0}
GATE = 0.0015
TRENDS_MARGIN = 0.0005
PAIRS = ((1, 2), (3, 4), (5, 6))
EPOCHS, BATCH_SIZE, LEARNING_RATE = 25, 2048, 1e-3
DISTANCE_CAP, CLOSURE_CAP, LONG_CLOSURE_DAYS = 8, 15, 5
HORIZON = pd.Timedelta(days=r3.HORIZON)
EVENTS = ("Promo", "IsHoliday", "SchoolHoliday")
INTERVALS = {"Jan,Apr,Jul,Oct": 1, "Feb,May,Aug,Nov": 2, "Mar,Jun,Sept,Dec": 3}

# Category name -> (number of values, embedding size)
CATEGORIES: dict[str, tuple[int, int]] = {
    "StoreIdx": (1115, 50), "Dow": (7, 6), "Year": (3, 2), "Month": (12, 6), "Day": (31, 16), "Week": (53, 27),
    "Holiday": (4, 3), "Type": (4, 2), "Assortment": (3, 2), "StateIdx": (12, 6), "CompMonths": (26, 13),
    "Promo2Weeks": (27, 13), "Interval": (4, 2), "Promo2Phase": (4, 3),
    **{f"{event}{side}": (DISTANCE_CAP + 1, 4) for event in EVENTS for side in ("Since", "Until")},
    "ClosureSince": (CLOSURE_CAP + 1, 4), "ClosureUntil": (CLOSURE_CAP + 1, 4),
}


@dataclass(frozen=True)
class References:
    store: pd.DataFrame
    states: pd.DataFrame
    state_names: pd.DataFrame
    weather: pd.DataFrame
    trends: pd.DataFrame


@dataclass(frozen=True)
class Table:
    keys: pd.DataFrame
    sales: np.ndarray
    cats: np.ndarray
    nums: np.ndarray
    trends: np.ndarray
    is_train: np.ndarray
    is_hold: np.ndarray


def load_raw(stores: list[int] | None = None) -> pd.DataFrame:
    raw = r3.load_raw(stores)
    return raw.assign(StateHoliday=raw["StateHoliday"].astype(str))


def load_trends(path: Path) -> pd.DataFrame:
    """Weekly search values spread over their days, as one state series and one national series per state and date."""
    table = pd.read_csv(path)
    bounds = table["week"].str.split(" - ", expand=True)
    table = table.assign(Start=pd.to_datetime(bounds[0]), End=pd.to_datetime(bounds[1]))
    if table["End"].max() > r3.LAST_DEV_DATE:
        raise ValueError("Trends data must stop at the development cutoff")
    days = pd.concat([table.assign(Date=table["Start"] + pd.Timedelta(days=i)) for i in range(7)], ignore_index=True)
    national = days.loc[days["file"] == "Rossmann_DE", ["Date", "trend"]].rename(columns={"trend": "TrendDE"})
    regional = days.loc[days["file"] != "Rossmann_DE", ["file", "Date", "trend"]]
    regional = regional.assign(State=regional["file"].str.removeprefix("Rossmann_DE_").replace({"NI": "HB,NI"}))
    return regional.rename(columns={"trend": "TrendState"}).drop(columns="file").merge(
        national, on="Date", how="inner", validate="many_to_one")


def load_references() -> References:
    import build_cache

    state_names, weather, _ = build_cache.weather_features(r3.ROOT)
    external = r3.ROOT / "external"
    return References(pd.read_csv(r3.ROOT / "data" / "store.csv"), pd.read_csv(external / "store_states.csv"),
                      state_names, weather, load_trends(external / "googletrend.csv"))


def sorted_calendar(raw: pd.DataFrame) -> pd.DataFrame:
    cal = raw.sort_values(r3.KEYS).reset_index(drop=True)
    return cal.assign(Ordinal=(cal["Date"] - pd.Timestamp("2013-01-01")).dt.days,
                      IsHoliday=cal["StateHoliday"].ne("0").astype(int))


def distances(cal: pd.DataFrame, active: pd.Series, cap: int) -> tuple[pd.Series, pd.Series]:
    """Calendar days since the last active day and until the next one (0 = active today, cap = that many or more)."""
    ordinal = cal["Ordinal"].astype(float)
    marked = ordinal.where(active)
    last, following = marked.groupby(cal["Store"]).ffill(), marked.groupby(cal["Store"]).bfill()
    return ((ordinal - last).fillna(cap).clip(0, cap).astype(int),
            (following - ordinal).fillna(cap).clip(0, cap).astype(int))


def long_closures(cal: pd.DataFrame) -> pd.Series:
    closed = cal["Open"].eq(0)
    continues = (closed.shift(fill_value=False) & cal["Store"].eq(cal["Store"].shift())
                 & cal["Ordinal"].diff().eq(1))
    run = (closed & ~continues).cumsum().where(closed)
    return closed & run.groupby(run).transform("size").ge(LONG_CLOSURE_DAYS)


def week_counts(cal: pd.DataFrame, active: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Active rows among the last seven (including today) and the next seven, as fractions."""
    total = active.astype(int).groupby(cal["Store"]).cumsum()
    grouped = total.groupby(cal["Store"])
    backward = total - grouped.shift(7).fillna(0)
    forward = grouped.shift(-7).fillna(grouped.transform("last")) - total
    return backward / 7.0, forward / 7.0


def store_averages(history: pd.DataFrame) -> pd.DataFrame:
    """Eight per-store averages from rows up to the origin, min-max scaled across stores."""
    opened = history[(history["Open"] == 1) & (history["Sales"] > 0)]
    grouped = opened.groupby("Store")
    total = grouped["Sales"].sum()
    shares = {"PromoShare": opened["Promo"].eq(1), "HolidayShare": opened["IsHoliday"].eq(1),
              "SaturdayShare": opened["DayOfWeek"].eq(6)}
    table = pd.DataFrame({
        "SalesPerDay": grouped["Sales"].mean(), "CustomersPerDay": grouped["Customers"].mean(),
        "SalesPerCustomer": total / grouped["Customers"].sum(),
        **{name: opened[mask].groupby("Store")["Sales"].sum() / total for name, mask in shares.items()},
        "OpenRatio": history.groupby("Store")["Open"].mean(),
        "SchoolHolidayRatio": history.groupby("Store")["SchoolHoliday"].mean(),
    }).fillna(0.0)
    return (table - table.min()) / (table.max() - table.min()).replace(0, 1)


def category_columns(cal: pd.DataFrame, refs: References) -> pd.DataFrame:
    info = cal[["Store"]].merge(refs.store, on="Store", how="left", validate="many_to_one")
    info = info.merge(refs.states, on="Store", how="left", validate="many_to_one")
    state_codes = {state: i for i, state in enumerate(sorted(refs.states["State"].unique()))}
    date = cal["Date"].dt
    week = date.isocalendar().week.astype(int)
    months = (date.year - info["CompetitionOpenSinceYear"]) * 12 + date.month - info["CompetitionOpenSinceMonth"]
    weeks = (date.year - info["Promo2SinceYear"]) * 52 + week - info["Promo2SinceWeek"]
    started = info["Promo2"].eq(1) & weeks.ge(0)
    interval = info["PromoInterval"].map(INTERVALS).fillna(0).astype(int)
    columns = {
        "StoreIdx": cal["Store"] - 1, "Dow": cal["DayOfWeek"] - 1, "Year": date.year - 2013, "Month": date.month - 1,
        "Day": date.day - 1, "Week": week - 1,
        "Holiday": cal["StateHoliday"].map({"0": 0, "a": 1, "b": 2, "c": 3}),
        "Type": info["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3}),
        "Assortment": info["Assortment"].map({"a": 0, "b": 1, "c": 2}), "StateIdx": info["State"].map(state_codes),
        "CompMonths": months.where(months >= 0).clip(upper=24).fillna(25),
        "Promo2Weeks": weeks.where(started).clip(upper=25).fillna(26), "Interval": interval,
        "Promo2Phase": ((date.month - interval) % 3).where(started & interval.gt(0), 3),
    }
    for event in EVENTS:
        columns[f"{event}Since"], columns[f"{event}Until"] = distances(cal, cal[event].eq(1), DISTANCE_CAP)
    columns["ClosureSince"], columns["ClosureUntil"] = distances(cal, long_closures(cal), CLOSURE_CAP)
    table = pd.DataFrame(columns)[list(CATEGORIES)]
    if table.isna().any().any():
        raise ValueError("a category is missing")
    table = table.astype("int64")
    for name, (size, _) in CATEGORIES.items():
        if not table[name].between(0, size - 1).all():
            raise ValueError(f"{name} is outside 0..{size - 1}")
    return table


def numeric_columns(cal: pd.DataFrame, refs: References, history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric inputs shared by both arms, and the two Trends inputs used only by `nn_trends`."""
    info = cal[["Store", "Date"]].merge(refs.store[["Store", "CompetitionDistance"]], on="Store", how="left")
    info = info.merge(refs.states, on="Store", how="left").merge(refs.state_names, on="Store", how="left")
    info = info.merge(refs.weather, on=["StateName", "Date"], how="left", validate="many_to_one")
    info = info.merge(refs.trends, on=["State", "Date"], how="left", validate="many_to_one")
    info = info.merge(store_averages(history), left_on="Store", right_index=True, how="left", validate="many_to_one")
    if len(info) != len(cal) or info[["Mean_TemperatureC", "TrendState", "TrendDE", "SalesPerDay"]].isna().any().any():
        raise ValueError("numeric inputs changed the rows or have gaps")
    columns = {
        "Promo": cal["Promo"], "SchoolHoliday": cal["SchoolHoliday"],
        "Distance": np.log1p(info["CompetitionDistance"]).fillna(0) / 10.0,
        **{c: info[c] / 40.0 for c in ("Max_TemperatureC", "Mean_TemperatureC", "Min_TemperatureC")},
        "Humidity": info["Mean_Humidity"] / 100.0, "Wind": info["Max_Wind_SpeedKm_h"] / 100.0,
        "Rainfall": info["Precipitationmm"].clip(0, 30) / 30.0, "Cloud": info["CloudCover"] / 8.0,
        **{c: info[c] for c in refs.weather.columns if c.startswith("Weather_")},
        **{c: info[c] for c in ("SalesPerDay", "CustomersPerDay", "SalesPerCustomer", "PromoShare", "HolidayShare",
                                "SaturdayShare", "OpenRatio", "SchoolHolidayRatio")},
    }
    for event in EVENTS:
        columns[f"{event}Back7"], columns[f"{event}Next7"] = week_counts(cal, cal[event].eq(1))
    numeric = pd.DataFrame({name: np.asarray(values, dtype="float32") for name, values in columns.items()})
    return numeric.fillna(0.0), info[["TrendDE", "TrendState"]].astype("float32") / 100.0


def build_table(raw: pd.DataFrame, refs: References, origin: pd.Timestamp) -> Table:
    cal = sorted_calendar(raw[raw["Date"] <= origin + HORIZON])
    numeric, trends = numeric_columns(cal, refs, cal[cal["Date"] <= origin])
    scored = cal["Open"].eq(1) & cal["Sales"].gt(0)
    is_train = (scored & cal["Date"].le(origin)).to_numpy()
    return Table(cal[r3.KEYS], cal["Sales"].to_numpy(float), category_columns(cal, refs).to_numpy(),
                 numeric.to_numpy("float32"), trends.to_numpy("float32"), is_train, scored.to_numpy() & ~is_train)


def train_and_predict(cats: np.ndarray, nums: np.ndarray, sales: np.ndarray, is_train: np.ndarray,
                      is_hold: np.ndarray, net: int, epochs: int, device: str) -> np.ndarray:
    import torch
    from torch import nn

    class Residual(nn.Module):
        def __init__(self, width: int, hidden: int, dropout: float) -> None:
            super().__init__()
            self.expand, self.contract = nn.Linear(width, hidden), nn.Linear(hidden, width)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + self.contract(self.dropout(torch.relu(self.expand(x)))))

    class Network(nn.Module):
        def __init__(self, n_numeric: int) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList(nn.Embedding(size, dim) for size, dim in CATEGORIES.values())
            width = sum(dim for _, dim in CATEGORIES.values()) + n_numeric
            self.body = nn.Sequential(nn.Dropout(0.03), Residual(width, 512, 0.2), Residual(width, 256, 0.0),
                                      nn.Linear(width, 1), nn.Sigmoid())
            for module in self.modules():
                if isinstance(module, nn.Embedding):
                    nn.init.uniform_(module.weight, -0.05, 0.05)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

        def forward(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            embedded = [layer(c[:, i]) for i, layer in enumerate(self.embeddings)]
            return self.body(torch.cat([*embedded, x], dim=1)).squeeze(1)

    torch.manual_seed(net)
    log_sales = np.log(sales[is_train])
    low, high = float(log_sales.min()), float(log_sales.max())
    target = torch.tensor((log_sales - low) / (high - low), dtype=torch.float32, device=device)
    train_c, train_x = torch.tensor(cats[is_train], device=device), torch.tensor(nums[is_train], device=device)
    model = Network(nums.shape[1]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-7)
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(target), device=device).split(BATCH_SIZE):
            optimiser.zero_grad(set_to_none=True)
            loss = torch.abs(model(train_c[batch], train_x[batch]) - target[batch]).mean()
            loss.backward()
            optimiser.step()
    model.eval()
    with torch.no_grad():
        hold_c, hold_x = torch.tensor(cats[is_hold], device=device), torch.tensor(nums[is_hold], device=device)
        scaled = torch.cat([model(c, x) for c, x in zip(hold_c.split(65536), hold_x.split(65536))]).cpu().numpy()
    return np.exp(scaled.astype(float) * (high - low) + low) * r6.LOG_SCALE


def run_fits(out: Path, refs: References, stores: list[int] | None, epochs: int, device: str) -> None:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    raw = load_raw(stores)
    for window in WINDOWS:
        pending = [(a, n) for a in ARMS for n in NETS if not r3.prediction_path(out, window, a, n).exists()]
        if not pending:
            continue
        origin = pd.Timestamp(window)
        table = build_table(raw, refs, origin)
        hold = table.keys[table.is_hold].reset_index(drop=True).assign(Sales=table.sales[table.is_hold])
        hold = hold.assign(Horizon=(hold["Date"] - origin).dt.days)
        if not hold["Horizon"].between(1, r3.HORIZON).all():
            raise ValueError("a scored row falls outside its window")
        for arm, net in pending:
            nums = np.hstack([table.nums, table.trends]) if ARMS[arm] else table.nums
            pred = train_and_predict(table.cats, nums, table.sales, table.is_train, table.is_hold, net, epochs, device)
            if not np.isfinite(pred).all():
                raise ValueError(f"{window}/{arm}/{net}: non-finite predictions")
            path = r3.prediction_path(out, window, arm, net)
            temporary = path.with_name("tmp_" + path.name)
            hold.assign(Prediction=pred).to_csv(temporary, index=False)
            temporary.replace(path)
            print(f"{window} {arm:9s} net {net} train_rows {int(table.is_train.sum())} "
                  f"rmspe {r3.rmspe(hold['Sales'].to_numpy(float), pred):.5f}", flush=True)


def self_test(refs: References) -> None:
    """Future sales must never change any input or training target, while past sales must change the averages."""
    raw = load_raw(list(range(1, 61)))
    for text in ("2014-07-31", "2015-04-26"):
        origin = pd.Timestamp(text)
        future = raw["Date"] > origin
        poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17),
                              Customers=raw["Customers"].where(~future, raw["Customers"] * 2 + 5))
        past = raw.assign(Sales=raw["Sales"].where(future | raw["Store"].ne(1), raw["Sales"] * 2))
        clean, dirty, changed = (build_table(r, refs, origin) for r in (raw, poisoned, past))
        train = clean.is_train
        unchanged = (np.array_equal(clean.cats, dirty.cats) and np.array_equal(clean.nums, dirty.nums)
                     and np.array_equal(clean.trends, dirty.trends) and np.array_equal(train, dirty.is_train)
                     and np.array_equal(clean.sales[train], dirty.sales[train]))
        if not unchanged or np.array_equal(clean.sales, dirty.sales) or np.array_equal(clean.nums, changed.nums):
            raise AssertionError(f"{text}: leak test failed")
        if clean.keys["Date"][train].max() > origin or clean.keys["Date"][clean.is_hold].min() <= origin:
            raise AssertionError(f"{text}: training and scored dates overlap")
    demo = sorted_calendar(pd.DataFrame({
        "Store": 1, "Date": pd.date_range("2014-01-01", periods=9), "Open": [1, 0, 0, 0, 0, 0, 1, 0, 1],
        "StateHoliday": "0"}))
    if long_closures(demo).tolist() != [False, True, True, True, True, True, False, False, False]:
        raise AssertionError("long closure detection failed")
    print("SELF TEST PASSED", flush=True)


def test_like_keys(test_csv: Path) -> pd.DataFrame:
    """Keys of rows in the real test's stores that are not within 14 days of a long closure."""
    cal = sorted_calendar(load_raw())
    since, until = distances(cal, long_closures(cal), CLOSURE_CAP)
    stores = set(pd.read_csv(test_csv, usecols=["Store"])["Store"])
    keep = cal["Store"].isin(stores) & since.ge(CLOSURE_CAP) & until.ge(CLOSURE_CAP)
    rows = cal.loc[keep, r3.KEYS]
    return rows.assign(Date=rows["Date"].dt.strftime("%Y-%m-%d"), TestLike=True)


def load_window(window: str, full_out: Path, nn_out: Path, test_like: pd.DataFrame) -> pd.DataFrame:
    sources = [("full", m, full_out) for m in NETS] + [(arm, n, nn_out) for arm in ARMS for n in NETS]
    keys = [*r3.KEYS, "Sales", "Horizon"]
    merged: pd.DataFrame | None = None
    for kind, member, folder in sources:
        part = pd.read_csv(r3.prediction_path(folder, window, kind, member)).astype({"Sales": float})
        part = part.rename(columns={"Prediction": f"{kind}_{member}"})
        joined = part if merged is None else merged.merge(part, on=keys, how="inner", validate="one_to_one")
        if len(joined) != len(part):
            raise ValueError(f"{window}/{kind}/{member}: scored rows or targets differ")
        merged = joined
    result = merged.merge(test_like, on=r3.KEYS, how="left", validate="one_to_one")
    return result.assign(TestLike=result["TestLike"].eq(True))


def blend(frame: pd.DataFrame, arm: str, members: tuple[int, ...], weight: float) -> np.ndarray:
    full = np.log1p(r3.log_mean([frame[f"full_{m}"].to_numpy() for m in members]))
    network = np.log1p(r3.log_mean([frame[f"{arm}_{m}"].to_numpy() for m in members]))
    return np.expm1((1.0 - weight) * full + weight * network)


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    def score(frame: pd.DataFrame, members: tuple[int, ...], weight: float, only_test_like: bool) -> float:
        mask = frame["TestLike"].to_numpy() if only_test_like else np.ones(len(frame), dtype=bool)
        return r3.rmspe(frame["Sales"].to_numpy()[mask], blend(frame, arm, members, weight)[mask])

    def gains(members: tuple[int, ...], weight: float, only_test_like: bool) -> dict[str, float]:
        return {w: score(f, members, 0.0, only_test_like) - score(f, members, weight, only_test_like)
                for w, f in frames.items()}

    def mean(values: dict[str, float]) -> float:
        return float(np.mean(list(values.values())))

    main_gains, all_store_gains = gains(NETS, NN_WEIGHT, True), gains(NETS, NN_WEIGHT, False)
    pair_gains = [mean(gains(pair, NN_WEIGHT, True)) for pair in PAIRS]
    newest_gain = float(np.mean([main_gains[w] for w in r6.FRESH_WINDOWS]))
    checks = {
        "mean_test_like_gain": mean(main_gains) >= GATE,
        "four_windows_improve": sum(g > 0 for g in main_gains.values()) >= 4,
        "both_summer_windows_improve": all(main_gains[w] > 0 for w in r6.SUMMER_WINDOWS),
        "newest_windows_mean_gain_positive": newest_gain > 0,
        "every_pair_gains": all(g > 0 for g in pair_gains),
        "all_store_mean_not_worse": mean(all_store_gains) >= 0,
    }
    error_correlation = {
        w: float(np.corrcoef(np.log(blend(f, arm, NETS, 0.0) / f["Sales"]),
                             np.log(blend(f, arm, NETS, 1.0) / f["Sales"]))[0, 1]) for w, f in frames.items()}
    return {
        "test_like_gains": main_gains, "mean_test_like_gain": mean(main_gains),
        "all_store_gains": all_store_gains, "mean_all_store_gain": mean(all_store_gains),
        "newest_windows_mean_gain": newest_gain, "pair_mean_gains": pair_gains,
        "test_like_rmspe": {"full6": {w: score(f, NETS, 0.0, True) for w, f in frames.items()},
                            "blend": {w: score(f, NETS, NN_WEIGHT, True) for w, f in frames.items()},
                            "nn_alone": {w: score(f, NETS, 1.0, True) for w, f in frames.items()}},
        "diagnostics_only": {name: mean(gains(NETS, weight, True)) for name, weight in DIAGNOSTIC_WEIGHTS.items()},
        "error_correlation_with_full6": error_correlation,
        "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values())),
    }


def summarise(nn_out: Path, full_out: Path, test_csv: Path) -> dict[str, object]:
    test_like = test_like_keys(test_csv)
    frames = {w: load_window(w, full_out, nn_out, test_like) for w in WINDOWS}
    results = {arm: judge(arm, frames) for arm in ARMS}
    passed = [arm for arm in ARMS if results[arm]["PASS"]]
    chosen = passed[0] if passed else None
    if len(passed) == 2:
        difference = results["nn_trends"]["mean_test_like_gain"] - results["nn"]["mean_test_like_gain"]
        chosen = "nn_trends" if difference >= TRENDS_MARGIN else "nn"
    return {"gate": GATE, "nn_weight": NN_WEIGHT,
            "rows": {w: {"all": len(f), "test_like": int(f["TestLike"].sum())} for w, f in frames.items()},
            "results": results, "chosen": chosen}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="60 stores and 2 epochs; not a result")
    parser.add_argument("--summarise-only", action="store_true")
    parser.add_argument("--full", type=Path, help="round 6 output folder that holds the `full` predictions")
    parser.add_argument("--test-csv", type=Path, help="real test.csv, used only for its list of stores")
    args = parser.parse_args()
    if args.summarise_only:
        if args.full is None or args.test_csv is None:
            parser.error("--summarise-only needs --full and --test-csv")
        summary = summarise(args.out, args.full, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
        print("ROUND7 SUMMARY COMPLETE", flush=True)
        return
    r6.check_design()
    refs = load_references()
    if args.self_test:
        self_test(refs)
        return
    run_fits(args.out, refs, list(range(1, 61)) if args.smoke else None, 2 if args.smoke else EPOCHS, args.device)
    print("ROUND7 FITS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

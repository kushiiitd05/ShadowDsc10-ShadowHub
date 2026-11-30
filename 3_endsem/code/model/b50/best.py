"""DSC10 R1/R2: the Rossmann round 12 `winner` recipe trained from scratch on DSC10 data. The rules are in RULES.md.

The modules in recipe/ are exact copies. This file changes only the settings RULES.md lists. The 42-day horizon must be
set on round3 before the other recipe modules are imported, because round7_nn reads it on import.
Steps: self-test, tables, trees (LightGBM environment) and nets (PyTorch environment). Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "recipe"))

import round3 as r3  # noqa: E402

HORIZON_DAYS = 42
LAST_DATE = pd.Timestamp("2015-06-19")
r3.HORIZON = HORIZON_DAYS
r3.LAST_DEV_DATE = LAST_DATE

import round4 as r4  # noqa: E402
import round6 as r6  # noqa: E402
import round7_nn as r7  # noqa: E402
import round9 as r9  # noqa: E402
import round9_features as rf  # noqa: E402
import round12_features as wf  # noqa: E402

ARMS = ("R1", "R2")
FOLDS = {2: "2015-02-13", 3: "2015-03-27", 4: "2015-05-08"}
OFFSETS = (0, 14, 28)
DENSE = r4.Arm(OFFSETS, r6.LGB_TREES, False)
MEMBERS = (1, 2, 3, 4, 5, 6)
BASE_FEATURES, ALL_FEATURES = 102, 135
EXTRA_FEATURES = (*r9.ARMS["both"], *wf.WINNER_COLUMNS)
SMOKE_TREES, SMOKE_EPOCHS = 20, 1
TEST_STORES = 60

# The only changes to round 7's network training: log1p target, squared error, and no 0.985 factor.
NETWORK_CHANGES = (
    ("log_sales = np.log(sales[is_train])", "log_sales = np.log1p(sales[is_train])"),
    ("loss = torch.abs(model(train_c[batch], train_x[batch]) - target[batch]).mean()",
     "loss = torch.square(model(train_c[batch], train_x[batch]) - target[batch]).mean()"),
    ("return np.exp(scaled.astype(float) * (high - low) + low) * r6.LOG_SCALE",
     "return np.expm1(scaled.astype(float) * (high - low) + low)"),
)


def use_arm(arm: str) -> Path:
    """Point every recipe module at this arm's data; they all read round3.ROOT."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    root = HERE / "arms" / arm
    if not (root / "data" / "train.csv").exists():
        raise FileNotFoundError(f"{root}: run convert.py first")
    r3.ROOT = root
    return root


def tables_folder(arm: str, kind: str) -> Path:
    return HERE / "tables" / arm / kind


def prediction_path(out: Path, arm: str, fold: int, kind: str, member: int) -> Path:
    return out / arm / f"fold{fold}_{kind}_{member}.csv.gz"


def all_origins() -> list[pd.Timestamp]:
    origins = {pd.Timestamp(o) for o in FOLDS.values()}
    origins.update(t for o in FOLDS.values() for t in r3.training_origins(o, OFFSETS))
    return sorted(origins)


# ---------------------------------------------------------------- feature tables

_WORKER: tuple[r3.Context, pd.DataFrame, pd.DataFrame, str] | None = None


def _init_worker(arm: str) -> None:
    global _WORKER
    use_arm(arm)
    _WORKER = (r3.make_context(r3.load_raw()), r7.load_raw(), r9.load_states(), arm)


def _save_table(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    table.to_pickle(temporary)
    temporary.replace(path)


def _build_origin(text: str) -> str:
    if _WORKER is None:
        raise RuntimeError("worker was not initialised")
    ctx, raw, states, arm = _WORKER
    origin = pd.Timestamp(text)
    _save_table(rf.build_extra(raw, rf.query_rows(raw, origin), states, origin),
                r9.extra_path(tables_folder(arm, "extra9"), origin))
    _save_table(wf.build_winner(raw, wf.query_rows(raw, origin), origin),
                r9.extra_path(tables_folder(arm, "extra12"), origin))
    # The block is written last, so its file means that all three tables are complete.
    _save_table(r3.build_block(ctx, origin), r3.block_path(tables_folder(arm, "blocks"), origin))
    return text


def build_tables(arm: str, jobs: int) -> None:
    use_arm(arm)
    for kind in ("blocks", "extra9", "extra12"):
        tables_folder(arm, kind).mkdir(parents=True, exist_ok=True)
    origins = all_origins()
    todo = [str(o.date()) for o in origins if not r3.block_path(tables_folder(arm, "blocks"), o).exists()]
    print(f"{arm}: {len(origins)} origins needed, {len(todo)} to build", flush=True)
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(arm,)) as pool:
            for _ in pool.map(_build_origin, todo):
                pass
    print(f"{arm}: tables ready", flush=True)


# ---------------------------------------------------------------- shared checks and saving

def open_rows(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Every open store-day in the forecast window, including days with zero sales."""
    window = raw["Date"].gt(origin) & raw["Date"].le(origin + pd.Timedelta(days=HORIZON_DAYS))
    return raw.loc[window & raw["Open"].eq(1), r3.KEYS].sort_values(r3.KEYS).reset_index(drop=True)


def check_hold(hold: pd.DataFrame, raw: pd.DataFrame, origin: pd.Timestamp) -> None:
    found = hold[r3.KEYS].sort_values(r3.KEYS).reset_index(drop=True)
    expected = open_rows(raw, origin)
    if len(found) != len(expected) or not (found.to_numpy() == expected.to_numpy()).all():
        raise ValueError(f"{origin.date()}: forecast rows are not exactly the open rows")


def save_predictions(path: Path, hold: pd.DataFrame, pred: np.ndarray) -> None:
    if pred.shape != (len(hold),) or not np.isfinite(pred).all():
        raise ValueError(f"{path.name}: invalid predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("tmp_" + path.name)
    hold[r3.KEYS].assign(Prediction=np.clip(pred, 0.0, None)).to_csv(temporary, index=False)
    temporary.replace(path)
    print(f"saved {path.parent.name}/{path.name}: {len(hold)} rows", flush=True)


# ---------------------------------------------------------------- LightGBM

def add_extras(frame: pd.DataFrame, arm: str, origins: list[pd.Timestamp]) -> pd.DataFrame:
    with_growth = r9.add_extras(frame, tables_folder(arm, "extra9"), origins)
    return r9.add_extras(with_growth, tables_folder(arm, "extra12"), origins)


def feature_names(ctx: r3.Context) -> list[str]:
    names = [*ctx.features, *EXTRA_FEATURES]
    if len(ctx.features) != BASE_FEATURES or len(names) != ALL_FEATURES or len(set(names)) != ALL_FEATURES:
        raise ValueError(f"expected {ALL_FEATURES} different features, found {len(set(names))}")
    return names


def run_trees(arm: str, out: Path, threads: int, folds: list[int], members: tuple[int, ...], trees: int) -> None:
    use_arm(arm)
    raw = r3.load_raw()
    features = feature_names(r3.make_context(raw))
    blocks = tables_folder(arm, "blocks")
    for fold in folds:
        pending = [m for m in members if not prediction_path(out, arm, fold, "lgb", m).exists()]
        if not pending:
            continue
        origin = pd.Timestamp(FOLDS[fold])
        train = add_extras(r4.training_rows(blocks, FOLDS[fold], DENSE), arm, r3.training_origins(FOLDS[fold], OFFSETS))
        if train["Date"].max() > origin:
            raise ValueError("a training target is later than the forecast origin")
        hold = add_extras(r3.load_blocks(blocks, [origin]), arm, [origin])
        check_hold(hold, raw, origin)
        target = np.log1p(train["Sales"].to_numpy(float))
        print(f"{arm} fold {fold}: {len(train)} training rows, {len(hold)} open rows to forecast", flush=True)
        for member in pending:
            pred = r6.fit_lgb(train, hold, features, target, None, member, threads, trees, r6.COLSAMPLE)
            save_predictions(prediction_path(out, arm, fold, "lgb", member), hold, np.expm1(pred))


# ---------------------------------------------------------------- networks

def network_function() -> Callable[..., np.ndarray]:
    """Round 7's training function with exactly the changes in NETWORK_CHANGES, each found exactly once."""
    source = inspect.getsource(r7.train_and_predict)
    for old, new in NETWORK_CHANGES:
        if source.count(old) != 1:
            raise ValueError(f"round 7 has changed; expected exactly one: {old}")
        source = source.replace(old, new)
    namespace = dict(vars(r7))
    exec(compile(source, "round7_for_dsc10", "exec"), namespace)  # our own reviewed source, not outside input
    return namespace["train_and_predict"]


def load_references() -> r7.References:
    """Round 7's inputs, with zero Trends: its tables require them, but the chosen `nn` networks do not use them."""
    import build_cache

    state_names, weather, _ = build_cache.weather_features(r3.ROOT)
    states = pd.read_csv(r3.ROOT / "external" / "store_states.csv")
    index = pd.MultiIndex.from_product([sorted(states["State"].unique()), sorted(weather["Date"].unique())],
                                       names=["State", "Date"])
    trends = pd.DataFrame({"TrendState": 0.0, "TrendDE": 0.0}, index=index).reset_index()
    return r7.References(pd.read_csv(r3.ROOT / "data" / "store.csv"), states, state_names, weather, trends)


def network_table(raw: pd.DataFrame, refs: r7.References, origin: pd.Timestamp) -> r7.Table:
    """Round 7's table, but forecasting every open row instead of only those with positive sales."""
    table = r7.build_table(raw, refs, origin)
    cal = r7.sorted_calendar(raw[raw["Date"] <= origin + r7.HORIZON])
    if not cal[r3.KEYS].equals(table.keys):
        raise ValueError("the network table's rows have changed")
    return replace(table, is_hold=(cal["Open"].eq(1) & cal["Date"].gt(origin)).to_numpy())


def run_nets(arm: str, out: Path, device: str, folds: list[int], members: tuple[int, ...], epochs: int) -> None:
    use_arm(arm)
    train_and_predict = network_function()
    raw, refs = r7.load_raw(), load_references()
    for fold in folds:
        pending = [m for m in members if not prediction_path(out, arm, fold, "net", m).exists()]
        if not pending:
            continue
        origin = pd.Timestamp(FOLDS[fold])
        table = network_table(raw, refs, origin)
        hold = table.keys[table.is_hold].reset_index(drop=True)
        check_hold(hold, raw, origin)
        if table.keys["Date"][table.is_train].max() > origin:
            raise ValueError("a training target is later than the forecast origin")
        print(f"{arm} fold {fold}: {int(table.is_train.sum())} training rows, {len(hold)} open rows", flush=True)
        for member in pending:
            pred = train_and_predict(table.cats, table.nums, table.sales, table.is_train, table.is_hold, member,
                                     epochs, device)
            save_predictions(prediction_path(out, arm, fold, "net", member), hold, pred)


# ---------------------------------------------------------------- self-test

def check_settings() -> None:
    if r7.HORIZON != pd.Timedelta(days=HORIZON_DAYS) or r3.HORIZON != HORIZON_DAYS:
        raise AssertionError("the 42-day horizon was set too late")
    for text in FOLDS.values():
        origins = r3.training_origins(text, OFFSETS)
        last_target = max(origins) + pd.Timedelta(days=HORIZON_DAYS)
        if len(origins) != len(set(origins)) or last_target != pd.Timestamp(text):
            raise AssertionError(f"{text}: wrong training origins")
    if max(pd.Timestamp(t) for t in FOLDS.values()) + pd.Timedelta(days=HORIZON_DAYS) != LAST_DATE:
        raise AssertionError("the last fold must end on the last provided date")
    network_function()


def feature_tables(raw: pd.DataFrame, states: pd.DataFrame, refs: r7.References,
                   origin: pd.Timestamp) -> tuple[list[pd.DataFrame], r7.Table]:
    """Every model input for one origin. The block's own sales and customers are targets, so they are left out."""
    text_raw = raw.assign(StateHoliday=raw["StateHoliday"].astype(str))
    block = r3.build_block(r3.make_context(raw), origin).drop(columns=["Sales", "Customers"])
    frames = [block, rf.build_extra(text_raw, rf.query_rows(text_raw, origin), states, origin),
              wf.build_winner(text_raw, wf.query_rows(text_raw, origin), origin)]
    return frames, network_table(text_raw, refs, origin)


def check_no_leak(text: str) -> None:
    """Changing later sales must not change any input or training target; changing earlier sales must."""
    origin = pd.Timestamp(text)
    raw = r3.load_raw(list(range(1, TEST_STORES + 1)))
    states, refs = r9.load_states(), load_references()
    future = raw["Date"].gt(origin)
    poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17),
                          Customers=raw["Customers"].where(~future, raw["Customers"] * 2 + 5))
    recent = raw["Date"].le(origin) & raw["Date"].gt(origin - pd.Timedelta(days=28))
    past = raw.assign(Sales=raw["Sales"].where(~recent, raw["Sales"] * 2))
    (clean, net), (dirty, dirty_net), (changed, changed_net) = (
        feature_tables(r, states, refs, origin) for r in (raw, poisoned, past))
    if not all(a.equals(b) for a, b in zip(clean, dirty)):
        raise AssertionError(f"{text}: later sales changed a LightGBM input")
    if any(a.equals(b) for a, b in zip(clean, changed)) or np.array_equal(net.nums, changed_net.nums):
        raise AssertionError(f"{text}: the leak test cannot detect changes")
    same = (np.array_equal(net.cats, dirty_net.cats) and np.array_equal(net.nums, dirty_net.nums)
            and np.array_equal(net.is_train, dirty_net.is_train) and np.array_equal(net.is_hold, dirty_net.is_hold)
            and np.array_equal(net.sales[net.is_train], dirty_net.sales[net.is_train]))
    if not same:
        raise AssertionError(f"{text}: later sales changed a network input")


def check_zero_sales_rows() -> None:
    """An open forecast day with zero sales must still be forecast by both model types."""
    origin = pd.Timestamp(FOLDS[4])
    raw = r3.load_raw(list(range(1, TEST_STORES + 1)))
    first = open_rows(raw, origin).iloc[0]
    target = raw["Store"].eq(first["Store"]) & raw["Date"].eq(first["Date"])
    zeroed = raw.assign(Sales=raw["Sales"].where(~target, 0))
    check_hold(r3.build_block(r3.make_context(zeroed), origin), zeroed, origin)
    text_raw = zeroed.assign(StateHoliday=zeroed["StateHoliday"].astype(str))
    table = network_table(text_raw, load_references(), origin)
    check_hold(table.keys[table.is_hold], zeroed, origin)


def self_test(arm: str) -> None:
    use_arm(arm)
    check_settings()
    raw = r3.load_raw()
    if raw["Date"].max() != LAST_DATE:
        raise AssertionError("the data must end on the last provided date")
    feature_names(r3.make_context(raw))
    states = r9.load_states()["State"].nunique()
    if (states == 1) != (arm == "R1"):
        raise AssertionError(f"{arm} has {states} state(s)")
    for text in FOLDS.values():
        check_no_leak(text)
        print(f"{arm} {text}: leak test passed", flush=True)
    check_zero_sales_rows()
    print(f"{arm}: SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "tables", "trees", "nets"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "predictions")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="fold 2, one member, tiny training; not a result")
    args = parser.parse_args()
    if args.smoke and args.out == HERE / "predictions":
        parser.error("--smoke needs its own --out folder")
    folds, members = ([2], (1,)) if args.smoke else (list(FOLDS), MEMBERS)
    check_settings()
    if args.step == "self-test":
        self_test(args.arm)
    elif args.step == "tables":
        build_tables(args.arm, args.jobs)
    elif args.step == "trees":
        run_trees(args.arm, args.out, args.threads, folds, members, SMOKE_TREES if args.smoke else r6.LGB_TREES)
    else:
        run_nets(args.arm, args.out, args.device, folds, members, SMOKE_EPOCHS if args.smoke else r7.EPOCHS)
    print(f"{args.arm} {args.step} COMPLETE", flush=True)


if __name__ == "__main__":
    main()

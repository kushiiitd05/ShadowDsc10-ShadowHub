"""Rossmann round 3: four fixed changes tested against the round 2 setup (102 features, inverse-square weights).

Arms: dense (training blocks from three sets of origins), holiday (official summer-holiday dates by state),
season (extra member trained only on nearby months), twopart (customers x sales per customer, extra member).

Rules fixed before any result:
- Development data stops at 2015-06-13. Windows are 48 days long; 2014-07-31 matches the test season.
- dense and holiday are 3-seed blends compared with the 3-seed base. season and twopart are averaged with the
  3-seed base and compared with a 6-seed base, so both sides of every comparison use the same number of models.
- Pass: mean raw RMSPE gain >= GATE, at least 2 of 3 windows improve, the season window improves, and (dense and
  holiday only) every seed has a positive mean gain.
Weather is REALISED (hindsight), as in round 2. Holiday dates were published in advance.

Run from a bundle made by make_bundle.py:  python round3.py --out results --threads 32 --build-jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "codex")]

LAST_DEV_DATE = pd.Timestamp("2015-06-13")
TRAIN_START = pd.Timestamp("2013-07-01")
HORIZON = 48
WINDOWS = ("2014-07-31", "2015-03-09", "2015-04-26")
SEASON_WINDOW = "2014-07-31"
DENSE_OFFSETS = (0, 16, 32)
BASE_SEEDS = (1, 2, 3)
CONTROL_SEEDS = (4, 5, 6)
GATE = 0.0015
SUMMER_COLUMNS = ["SummerDaysToStart", "SummerDaysToEnd", "InSummerHoliday"]
KEYS = ["Store", "Date"]
KINDS = ("base", "dense", "holiday", "season", "twopart")
CODEX_ROUND2_SEED1 = {"2015-03-09": 0.10779789861934641, "2015-04-26": 0.10373419996336666}


@dataclass(frozen=True)
class Context:
    raw: pd.DataFrame
    frame: pd.DataFrame
    api: dict[str, object]
    run_study: ModuleType
    winner: ModuleType
    states: pd.DataFrame
    state_names: pd.DataFrame
    weather: pd.DataFrame
    holidays: pd.DataFrame
    features: list[str]


def load_raw(stores: list[int] | None = None) -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["Date"], low_memory=False)
    if raw["Date"].max() > LAST_DEV_DATE:
        raise ValueError(f"development data must stop at {LAST_DEV_DATE.date()}")
    return raw if stores is None else raw[raw["Store"].isin(stores)].reset_index(drop=True)


def make_context(raw: pd.DataFrame) -> Context:
    import build_cache
    import features
    import gap_features
    import lag_features
    import run_study
    import schedule_features
    import store_cluster
    import winner_features

    api: dict[str, object] = {}
    for module in (features, gap_features, lag_features, schedule_features, store_cluster):
        api.update(vars(module))
    store = pd.read_csv(ROOT / "data" / "store.csv")
    api["store"] = store
    frame = features.engineer(raw, store)
    frame = frame[(frame["Open"] == 1) & (frame["Date"] >= TRAIN_START)].reset_index(drop=True)
    state_names, weather, weather_columns = build_cache.weather_features(ROOT)
    holidays = pd.read_csv(ROOT / "external" / "summer_holidays.csv", parse_dates=["Start", "End"])
    base = [*features.FEATURE_COLUMNS, *lag_features.NEW_FEATURE_COLUMNS, *gap_features.GAP_FEATURE_COLUMNS,
            *schedule_features.SCHEDULE_FEATURE_COLUMNS, *store_cluster.STORE_CLUSTER_FEATURE_COLUMNS,
            "Store_TE", "Horizon", "StateCode"]
    return Context(raw, frame, api, run_study, winner_features, pd.read_csv(ROOT / "external" / "store_states.csv"),
                   state_names, weather, holidays, [*base, *winner_features.NEW_COLUMNS, *weather_columns])


def summer_features(frame: pd.DataFrame, states: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """Days to the start and end of the state's summer holiday in that calendar year, clipped to +/-60."""
    keyed = frame[KEYS].assign(Year=frame["Date"].dt.year)
    merged = keyed.merge(states, on="Store", how="left", validate="many_to_one")
    merged = merged.merge(holidays, on=["State", "Year"], how="left", validate="many_to_one")
    if merged[["Start", "End"]].isna().any().any():
        raise ValueError("missing summer-holiday dates")
    return pd.DataFrame({
        "SummerDaysToStart": (merged["Start"] - merged["Date"]).dt.days.clip(-60, 60).to_numpy(),
        "SummerDaysToEnd": (merged["End"] - merged["Date"]).dt.days.clip(-60, 60).to_numpy(),
        "InSummerHoliday": merged["Date"].between(merged["Start"], merged["End"]).astype(int).to_numpy(),
    }, index=frame.index)


def build_block(ctx: Context, origin: pd.Timestamp) -> pd.DataFrame:
    """Features for the 48 days after `origin`, using the same code for training blocks and scored windows."""
    dates = ctx.frame["Date"]
    query = ctx.frame[(dates > origin) & (dates <= origin + pd.Timedelta(days=HORIZON))].copy()
    out = ctx.run_study.frozen(query, ctx.raw, origin, HORIZON, ctx.api)
    extra = ctx.winner.add_winner_features(query, ctx.raw, origin)
    out = out.merge(extra, on=KEYS, how="left", validate="one_to_one")
    codes = {state: i for i, state in enumerate(sorted(ctx.states["State"].unique()))}
    out["StateCode"] = out["Store"].map(ctx.states.set_index("Store")["State"]).map(codes).astype("int16")
    out = out.merge(ctx.state_names, on="Store", how="left", validate="many_to_one")
    out = out.merge(ctx.weather, on=["StateName", "Date"], how="left", validate="many_to_one")
    out = pd.concat([out, summer_features(out, ctx.states, ctx.holidays)], axis=1)
    if len(out) != len(query) or out.duplicated(KEYS).any():
        raise ValueError(f"{origin.date()}: feature assembly changed the rows")
    columns = [*ctx.features, *SUMMER_COLUMNS]
    floats = [c for c in columns if c != "StateCode"]
    keep = out[[*KEYS, "Sales", "Customers", *[c for c in columns if c not in KEYS]]]
    return keep.astype({c: "float32" for c in floats if c not in KEYS})


def training_origins(window: str, offsets: tuple[int, ...]) -> list[pd.Timestamp]:
    """Origins whose whole 48-day block ends on or before the window origin."""
    origins = []
    for offset in offsets:
        origin = pd.Timestamp(window) - pd.Timedelta(days=offset + HORIZON)
        while origin + pd.Timedelta(days=HORIZON) >= TRAIN_START:
            origins.append(origin)
            origin -= pd.Timedelta(days=HORIZON)
    return sorted(origins)


def season_months(window: str) -> set[int]:
    """The three months before the window's first month, up to its last month (May-Sep for Aug-Sep)."""
    start = pd.Timestamp(window) + pd.Timedelta(days=1)
    end = pd.Timestamp(window) + pd.Timedelta(days=HORIZON)
    span = (end.month - start.month) % 12
    return {(start.month - 4 + i) % 12 + 1 for i in range(span + 4)}


_CTX: Context | None = None


def _init_worker(stores: list[int] | None) -> None:
    global _CTX
    _CTX = make_context(load_raw(stores))


def _cache_block(job: tuple[str, str]) -> str:
    origin, path = job
    if _CTX is None:
        raise RuntimeError("worker was not initialised")
    temporary = Path(path + ".tmp")
    build_block(_CTX, pd.Timestamp(origin)).to_pickle(temporary)
    temporary.replace(path)
    return origin


def block_path(cache: Path, origin: pd.Timestamp) -> Path:
    return cache / f"block_{origin.date()}.pkl"


def build_cache_blocks(cache: Path, jobs: int, stores: list[int] | None) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for o in training_origins(w, DENSE_OFFSETS))
    todo = [(str(o.date()), str(block_path(cache, o))) for o in sorted(origins) if not block_path(cache, o).exists()]
    print(f"blocks: {len(origins)} total, {len(todo)} to build", flush=True)
    if not todo:
        return
    with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(stores,)) as pool:
        for done in pool.map(_cache_block, todo):
            print("built block", done, flush=True)


def load_blocks(cache: Path, origins: list[pd.Timestamp]) -> pd.DataFrame:
    return pd.concat([pd.read_pickle(block_path(cache, o)) for o in origins], ignore_index=True)


def training_rows(cache: Path, window: str, kind: str) -> pd.DataFrame:
    train = load_blocks(cache, training_origins(window, DENSE_OFFSETS if kind == "dense" else (0,)))
    train = train[(train["Sales"] > 0) & (train["Date"] >= TRAIN_START)]
    if kind == "season":
        train = train[train["Date"].dt.month.isin(season_months(window))]
    if kind == "twopart":
        train = train[train["Customers"] > 0]
    if train["Date"].max() > pd.Timestamp(window):
        raise ValueError("a training target is later than the forecast origin")
    return train.reset_index(drop=True)


def fit_predict(kind: str, train: pd.DataFrame, hold: pd.DataFrame, features: list[str], seed: int,
                threads: int, trees: int) -> np.ndarray:
    import lightgbm as lgb

    params = dict(objective="regression", n_estimators=trees, learning_rate=0.025, num_leaves=255,
                  min_child_samples=160, subsample=0.85, subsample_freq=1, colsample_bytree=0.15, reg_lambda=24.1,
                  extra_trees=False, n_jobs=threads, verbosity=-1, random_state=seed, deterministic=True,
                  force_col_wise=True)
    columns = [*features, *SUMMER_COLUMNS] if kind == "holiday" else features

    def fit(target: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        model = lgb.LGBMRegressor(**params)
        model.fit(train[columns], target, sample_weight=weight, categorical_feature=["StateCode"])
        return np.asarray(model.predict(hold[columns]))

    sales = train["Sales"].to_numpy(float)
    if kind == "twopart":
        customers = train["Customers"].to_numpy(float)
        return np.exp(fit(np.log(customers)) + fit(np.log(sales / customers)))
    target = sales / 10000.0
    weight = 1.0 / np.square(target)
    return np.clip(fit(target, weight / weight.mean()) * 10000.0, 0.0, None)


def rmspe(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(pred / actual - 1.0))))


def prediction_path(out: Path, window: str, kind: str, seed: int) -> Path:
    return out / "predictions" / f"{window}_{kind}_seed{seed}.csv.gz"


def run_fits(out: Path, cache: Path, features: list[str], threads: int, trees: int) -> None:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        hold = load_blocks(cache, [pd.Timestamp(window)])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        for kind in KINDS:
            seeds = (*BASE_SEEDS, *CONTROL_SEEDS) if kind == "base" else BASE_SEEDS
            pending = [s for s in seeds if not prediction_path(out, window, kind, s).exists()]
            if not pending:
                continue
            train = training_rows(cache, window, kind)
            for seed in pending:
                pred = fit_predict(kind, train, hold, features, seed, threads, trees)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{window}/{kind}/{seed}: non-finite predictions")
                path = prediction_path(out, window, kind, seed)
                temporary = path.with_name("tmp_" + path.name)
                hold[[*KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
                temporary.replace(path)
                score = rmspe(hold["Sales"].to_numpy(float), pred)
                print(f"{window} {kind:8s} seed {seed} train_rows {len(train)} rmspe {score:.5f}", flush=True)


def log_mean(preds: list[np.ndarray]) -> np.ndarray:
    return np.expm1(np.mean([np.log1p(p) for p in preds], axis=0))


def compare(candidate: dict[str, float], reference: dict[str, float]) -> dict[str, object]:
    gains = {w: reference[w] - candidate[w] for w in WINDOWS}
    mean_gain = float(np.mean(list(gains.values())))
    wins = sum(g > 0 for g in gains.values())
    return {"rmspe": candidate, "reference": reference, "gains": gains, "mean_gain": mean_gain,
            "windows_improved": wins,
            "passes_window_rule": bool(mean_gain >= GATE and wins >= 2 and gains[SEASON_WINDOW] > 0)}


def summarise(out: Path) -> dict[str, object]:
    scores: dict[str, dict[str, float]] = {}
    by_seed: dict[str, dict[int, dict[str, float]]] = {k: {s: {} for s in BASE_SEEDS} for k in KINDS}
    late: dict[str, dict[str, float]] = {}
    for window in WINDOWS:
        tables = {(k, s): pd.read_csv(prediction_path(out, window, k, s)) for k in KINDS
                  for s in ((*BASE_SEEDS, *CONTROL_SEEDS) if k == "base" else BASE_SEEDS)}
        first = tables[("base", 1)]
        if any(not t[[*KEYS, "Sales"]].equals(first[[*KEYS, "Sales"]]) for t in tables.values()):
            raise ValueError(f"{window}: models scored different rows")
        actual = first["Sales"].to_numpy(float)
        pred = {key: t["Prediction"].to_numpy(float) for key, t in tables.items()}
        blend = {k: log_mean([pred[(k, s)] for s in BASE_SEEDS]) for k in KINDS}
        blends = {"base3": blend["base"],
                  "base6": log_mean([pred[("base", s)] for s in (*BASE_SEEDS, *CONTROL_SEEDS)]),
                  "dense3": blend["dense"], "holiday3": blend["holiday"],
                  "season3_alone": blend["season"], "twopart3_alone": blend["twopart"],
                  "base3+season3": log_mean([blend["base"], blend["season"]]),
                  "base3+twopart3": log_mean([blend["base"], blend["twopart"]])}
        is_late = first["Horizon"].to_numpy() > 14
        for name, values in blends.items():
            scores.setdefault(name, {})[window] = rmspe(actual, values)
            late.setdefault(name, {})[window] = rmspe(actual[is_late], values[is_late])
        for kind in KINDS:
            for seed in BASE_SEEDS:
                by_seed[kind][seed][window] = rmspe(actual, pred[(kind, seed)])

    comparisons = {name: compare(scores[name], scores[reference]) for name, reference in (
        ("dense3", "base3"), ("holiday3", "base3"), ("base3+season3", "base6"), ("base3+twopart3", "base6"))}
    for kind in ("dense", "holiday"):
        seed_gains = {s: float(np.mean([by_seed["base"][s][w] - by_seed[kind][s][w] for w in WINDOWS]))
                      for s in BASE_SEEDS}
        comparisons[f"{kind}3"]["mean_gain_by_seed"] = seed_gains
        comparisons[f"{kind}3"]["all_seeds_gain"] = all(g > 0 for g in seed_gains.values())
    for result in comparisons.values():
        result["PASS"] = bool(result["passes_window_rule"] and result.get("all_seeds_gain", True))
    reproduction = {w: by_seed["base"][1][w] - v for w, v in CODEX_ROUND2_SEED1.items()}
    return {"gate": GATE, "scores": scores, "days_15_48": late, "comparisons": comparisons,
            "base_seed1_minus_codex_round2": reproduction}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--trees", type=int, default=1000, help="change only for smoke tests")
    parser.add_argument("--smoke-stores", type=int, default=None, help="smoke test only: use the first N stores")
    args = parser.parse_args()
    stores = None if args.smoke_stores is None else list(range(1, args.smoke_stores + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    build_cache_blocks(cache, args.build_jobs, stores)
    features = make_context(load_raw(stores)).features
    print(f"features: {len(features)} (+{len(SUMMER_COLUMNS)} in the holiday arm)", flush=True)
    run_fits(args.out, cache, features, args.threads, args.trees)
    summary = summarise(args.out)
    summary["smoke_test"] = args.smoke_stores is not None or args.trees != 1000
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1), flush=True)
    print("ROUND3 COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""Rossmann round 6: do different kinds of models beat simply adding seeds of the current best model?

Every candidate has six members and is compared with six seeds of the round 3 winner (`full`), using log means:
  subspace6      six LightGBM models, each on its own random 60% of the features (no picking afterwards)
  full3+logobj3  three `full` models plus three LightGBM models trained on log sales
  full3+xgb3     three `full` models plus three XGBoost models trained on log sales (winner-style, not a replica)
All members use the same dense training rows (origin offsets 0/16/32) and the same 102 features.
Log-target predictions are multiplied by 0.985, the published estimate quoted by the 1st-place write-up (not tuned).

Rules fixed before any result. A candidate passes only if:
- its mean gain over six windows is >= 0.0015 and at least 4 windows improve;
- both summer windows improve;
- its mean gain over the two FRESH windows (not scored before) is positive;
- each of three two-model replicate pairs has a positive mean gain against a matching pair of `full` seeds.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.

Run next to round3.py and round4.py. Different servers can fit different --kinds; then collect all predictions and
run with --summarise-only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round4 as r4

WINDOWS = ("2014-06-13", "2014-07-31", "2014-09-17", "2015-01-20", "2015-03-09", "2015-04-26")
FRESH_WINDOWS = ("2014-09-17", "2015-01-20")
SUMMER_WINDOWS = ("2014-06-13", "2014-07-31")
MEMBERS: dict[str, tuple[int, ...]] = {
    "full": (1, 2, 3, 4, 5, 6), "subspace": (1, 2, 3, 4, 5, 6), "logobj": (1, 2, 3), "xgb": (1, 2, 3)}
DENSE = r4.ARMS[r4.REFERENCE]
GATE = 0.0015
LOG_SCALE = 0.985
LGB_TREES = 1000
XGB_ROUNDS = 3000
SMOKE_TREES = 20
SUBSPACE_FRACTION = 0.6
SUBSPACE_SEED = 20261129
ALWAYS_KEEP = ("StateCode", "Horizon")
COLSAMPLE = 0.15

Member = tuple[str, int]
REFERENCE: list[Member] = [("full", m) for m in MEMBERS["full"]]
CANDIDATES: dict[str, list[Member]] = {
    "subspace6": [("subspace", m) for m in MEMBERS["subspace"]],
    "full3+logobj3": [(kind, m) for kind in ("full", "logobj") for m in (1, 2, 3)],
    "full3+xgb3": [(kind, m) for kind in ("full", "xgb") for m in (1, 2, 3)],
}
REFERENCE_PAIRS: list[list[Member]] = [[("full", i), ("full", i + 3)] for i in (1, 2, 3)]
CANDIDATE_PAIRS: dict[str, list[list[Member]]] = {
    "subspace6": [[("subspace", i), ("subspace", i + 3)] for i in (1, 2, 3)],
    "full3+logobj3": [[("full", i), ("logobj", i)] for i in (1, 2, 3)],
    "full3+xgb3": [[("full", i), ("xgb", i)] for i in (1, 2, 3)],
}


def check_design() -> None:
    horizon = pd.Timedelta(days=r3.HORIZON)
    ordered = [pd.Timestamp(w) for w in WINDOWS]
    if any(later < earlier + horizon for earlier, later in zip(ordered, ordered[1:])):
        raise AssertionError("evaluation windows overlap or are out of order")
    if ordered[-1] + horizon > r3.LAST_DEV_DATE:
        raise AssertionError("a window passes the development cutoff")
    for window in WINDOWS:
        if any(o + horizon > pd.Timestamp(window) for o in r3.training_origins(window, DENSE.offsets)):
            raise AssertionError(f"{window}: a training block ends after the window origin")
    if any(len(members) != len(REFERENCE) for members in CANDIDATES.values()):
        raise AssertionError("every candidate must have as many members as the reference")


def build_missing_blocks(cache: Path, jobs: int, stores: list[int] | None) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for o in r3.training_origins(w, DENSE.offsets))
    todo = [(str(o.date()), str(r3.block_path(cache, o))) for o in sorted(origins)
            if not r3.block_path(cache, o).exists()]
    print(f"blocks: {len(origins)} needed, {len(todo)} to build", flush=True)
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=r3._init_worker, initargs=(stores,)) as pool:
            for done in pool.map(r3._cache_block, todo):
                print("built block", done, flush=True)


def reuse_dense_predictions(out: Path, source: Path | None) -> None:
    """Round 4's `dense` predictions are the `full` members for seeds 1-3 on the four windows it scored."""
    if source is None:
        return
    for window in r4.WINDOWS:
        for seed in r4.SEEDS:
            target = r3.prediction_path(out, window, "full", seed)
            if not target.exists():
                shutil.copyfile(r3.prediction_path(source, window, r4.REFERENCE, seed), target)


def subspace_columns(features: list[str], member: int) -> list[str]:
    """The member's fixed random feature subset, the same in every window."""
    pool = [f for f in features if f not in ALWAYS_KEEP]
    rng = np.random.default_rng(SUBSPACE_SEED + member)
    chosen = set(rng.choice(pool, size=round(SUBSPACE_FRACTION * len(pool)), replace=False))
    return [f for f in features if f in chosen or f in ALWAYS_KEEP]


def fit_lgb(train: pd.DataFrame, hold: pd.DataFrame, columns: list[str], target: np.ndarray,
            weight: np.ndarray | None, seed: int, threads: int, trees: int, colsample: float) -> np.ndarray:
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        objective="regression", n_estimators=trees, learning_rate=0.025, num_leaves=255, min_child_samples=160,
        subsample=0.85, subsample_freq=1, colsample_bytree=colsample, reg_lambda=24.1, extra_trees=False,
        n_jobs=threads, verbosity=-1, random_state=seed, deterministic=True, force_col_wise=True)
    model.fit(train[columns], target, sample_weight=weight, categorical_feature=["StateCode"])
    return np.asarray(model.predict(hold[columns]))


def fit_xgb(train: pd.DataFrame, hold: pd.DataFrame, columns: list[str], target: np.ndarray, seed: int,
            threads: int, rounds: int) -> np.ndarray:
    import xgboost as xgb

    params = {"objective": "reg:squarederror", "eta": 0.02, "max_depth": 10, "subsample": 0.9,
              "colsample_bytree": 0.3, "tree_method": "hist", "max_bin": 256, "nthread": threads, "seed": seed}
    matrix = xgb.QuantileDMatrix(train[columns].to_numpy("float32"), label=target, max_bin=256, nthread=threads)
    booster = xgb.train(params, matrix, num_boost_round=rounds)
    return np.asarray(booster.predict(xgb.DMatrix(hold[columns].to_numpy("float32"), nthread=threads)))


def fit_member(kind: str, member: int, train: pd.DataFrame, hold: pd.DataFrame, features: list[str],
               threads: int, smoke: bool) -> np.ndarray:
    trees = SMOKE_TREES if smoke else LGB_TREES
    sales = train["Sales"].to_numpy(float)
    if kind == "full":
        return r3.fit_predict("base", train, hold, features, member, threads, trees)
    if kind == "subspace":
        target = sales / 10000.0
        weight = 1.0 / np.square(target)
        # A higher column rate keeps about as many features per tree as the full model has.
        pred = fit_lgb(train, hold, subspace_columns(features, member), target, weight / weight.mean(), member,
                       threads, trees, COLSAMPLE / SUBSPACE_FRACTION)
        return np.clip(pred * 10000.0, 0.0, None)
    if kind == "logobj":
        pred = fit_lgb(train, hold, features, np.log(sales), None, member, threads, trees, COLSAMPLE)
        return np.exp(pred) * LOG_SCALE
    if kind == "xgb":
        rounds = SMOKE_TREES if smoke else XGB_ROUNDS
        return np.exp(fit_xgb(train, hold, features, np.log(sales), member, threads, rounds)) * LOG_SCALE
    raise ValueError(f"unknown kind: {kind}")


def run_fits(out: Path, cache: Path, kinds: list[str], features: list[str], threads: int, smoke: bool) -> None:
    for window in WINDOWS:
        pending = [(k, m) for k in kinds for m in MEMBERS[k] if not r3.prediction_path(out, window, k, m).exists()]
        if not pending:
            continue
        train = r4.training_rows(cache, window, DENSE)
        hold = r3.load_blocks(cache, [pd.Timestamp(window)])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        for kind, member in pending:
            pred = fit_member(kind, member, train, hold, features, threads, smoke)
            if not np.isfinite(pred).all():
                raise ValueError(f"{window}/{kind}/{member}: non-finite predictions")
            path = r3.prediction_path(out, window, kind, member)
            temporary = path.with_name("tmp_" + path.name)
            hold[[*r3.KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
            temporary.replace(path)
            score = r3.rmspe(hold["Sales"].to_numpy(float), pred)
            print(f"{window} {kind:8s} member {member} train_rows {len(train)} rmspe {score:.5f}", flush=True)


def summarise(out: Path) -> dict[str, object]:
    blends: dict[str, dict[str, float]] = {name: {} for name in ("full6", *CANDIDATES)}
    late: dict[str, dict[str, float]] = {name: {} for name in blends}
    singles: dict[str, dict[str, float]] = {kind: {} for kind in MEMBERS}
    pair_gains: dict[str, list[dict[str, float]]] = {name: [{}, {}, {}] for name in CANDIDATES}
    for window in WINDOWS:
        tables = {(k, m): pd.read_csv(r3.prediction_path(out, window, k, m)) for k, ms in MEMBERS.items() for m in ms}
        first = tables[REFERENCE[0]]
        columns = [*r3.KEYS, "Sales", "Horizon"]
        if any(not table[columns].equals(first[columns]) for table in tables.values()):
            raise ValueError(f"{window}: models scored different rows")
        actual = first["Sales"].to_numpy(float)
        is_late = first["Horizon"].to_numpy() > 14
        pred = {key: table["Prediction"].to_numpy(float) for key, table in tables.items()}

        def blend(members: list[Member]) -> np.ndarray:
            return r3.log_mean([pred[member] for member in members])

        for name, members in {"full6": REFERENCE, **CANDIDATES}.items():
            values = blend(members)
            blends[name][window] = r3.rmspe(actual, values)
            late[name][window] = r3.rmspe(actual[is_late], values[is_late])
        for kind, members_of_kind in MEMBERS.items():
            singles[kind][window] = float(np.mean([r3.rmspe(actual, pred[(kind, m)]) for m in members_of_kind]))
        for name, pairs in CANDIDATE_PAIRS.items():
            for i, (pair, reference_pair) in enumerate(zip(pairs, REFERENCE_PAIRS)):
                pair_gains[name][i][window] = r3.rmspe(actual, blend(reference_pair)) - r3.rmspe(actual, blend(pair))

    results = {}
    for name in CANDIDATES:
        gains = {w: blends["full6"][w] - blends[name][w] for w in WINDOWS}
        mean_gain = float(np.mean(list(gains.values())))
        fresh_gain = float(np.mean([gains[w] for w in FRESH_WINDOWS]))
        pair_means = [float(np.mean(list(p.values()))) for p in pair_gains[name]]
        checks = {
            "mean_gain": mean_gain >= GATE,
            "four_windows_improve": sum(g > 0 for g in gains.values()) >= 4,
            "both_summer_windows_improve": all(gains[w] > 0 for w in SUMMER_WINDOWS),
            "fresh_windows_mean_gain_positive": fresh_gain > 0,
            "every_pair_gains": all(g > 0 for g in pair_means),
        }
        results[name] = {"gains": gains, "mean_gain": mean_gain, "fresh_windows_mean_gain": fresh_gain,
                         "pair_mean_gains": pair_means, "checks": {k: bool(v) for k, v in checks.items()},
                         "PASS": bool(all(checks.values()))}
    return {"gate": GATE, "blend_rmspe": blends, "blend_rmspe_days_15_48": late,
            "mean_single_model_rmspe": singles, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--reuse", type=Path, default=None, help="round 4 output folder, to reuse its dense fits")
    parser.add_argument("--kinds", nargs="+", choices=list(MEMBERS), default=list(MEMBERS))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="60 stores and 20 trees; not a result")
    parser.add_argument("--summarise-only", action="store_true")
    args = parser.parse_args()
    check_design()
    if not args.summarise_only:
        if args.cache is None or (args.smoke and args.reuse is not None):
            parser.error("--cache is required, and --smoke cannot reuse full predictions")
        stores = list(range(1, 61)) if args.smoke else None
        (args.out / "predictions").mkdir(parents=True, exist_ok=True)
        reuse_dense_predictions(args.out, args.reuse)
        build_missing_blocks(args.cache, args.build_jobs, stores)
        features = r3.make_context(r3.load_raw(stores)).features
        run_fits(args.out, args.cache, args.kinds, features, args.threads, args.smoke)
        print(f"ROUND6 FITS COMPLETE: {' '.join(args.kinds)}", flush=True)
    if args.summarise_only or set(args.kinds) == set(MEMBERS):
        summary = {"smoke_test": args.smoke, **summarise(args.out)}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1), flush=True)
        print("ROUND6 SUMMARY COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""Rossmann round 4: three fixed changes on top of round 3's winner (dense training origins).

Arms, each compared with `dense` using 3-seed log-mean blends: dense6 (six sets of origins instead of three),
trees2000 (2000 trees instead of 1000) and dense_holiday (official summer-holiday dates by state).

Rules fixed before any round 4 result. The three round 3 windows have been reused, so FRESH_WINDOW (not scored
before) is added as a check.
- dense6 and trees2000 pass if: mean gain >= 0.0015 over the four windows, at least 3 windows improve, both summer
  windows improve, and every seed's mean gain is positive.
- dense_holiday failed round 3's general rule, so this is a separate confirmation test of a summer-only effect. It
  passes if: the fresh-window gain is >= 0.0010 with every seed positive there, the four-window mean gain is
  positive, and no window is worse by more than 0.0005.
Weather is REALISED (hindsight), as in rounds 2 and 3. Development data stops at 2015-06-13.

Run next to round3.py in its bundle:
  python round4.py --out results4 --cache results/cache --round3 results --threads 32 --build-jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3

FRESH_WINDOW = "2014-06-13"
WINDOWS = (FRESH_WINDOW, *r3.WINDOWS)
SUMMER_WINDOWS = (FRESH_WINDOW, r3.SEASON_WINDOW)
SEEDS = (1, 2, 3)
REFERENCE = "dense"
GENERAL_GATE = 0.0015
HOLIDAY_FRESH_GATE = 0.0010
HOLIDAY_MAX_HARM = 0.0005


@dataclass(frozen=True)
class Arm:
    offsets: tuple[int, ...]
    trees: int
    holiday: bool


ARMS = {
    REFERENCE: Arm(r3.DENSE_OFFSETS, 1000, False),
    "dense6": Arm((0, 8, 16, 24, 32, 40), 1000, False),
    "trees2000": Arm(r3.DENSE_OFFSETS, 2000, False),
    "dense_holiday": Arm(r3.DENSE_OFFSETS, 1000, True),
}


def check_design() -> None:
    """Windows must not overlap or pass the data cutoff, and every training block must end by its window's origin."""
    horizon = pd.Timedelta(days=r3.HORIZON)
    ordered = sorted(pd.Timestamp(w) for w in WINDOWS)
    if any(later < earlier + horizon for earlier, later in zip(ordered, ordered[1:])):
        raise AssertionError("evaluation windows overlap")
    if ordered[-1] + horizon > r3.LAST_DEV_DATE:
        raise AssertionError("a window passes the development cutoff")
    for window in WINDOWS:
        for arm in ARMS.values():
            origins = r3.training_origins(window, arm.offsets)
            if len(origins) != len(set(origins)) or any(o + horizon > pd.Timestamp(window) for o in origins):
                raise AssertionError(f"{window}: duplicate or late training block")


def build_missing_blocks(cache: Path, jobs: int, stores: list[int] | None) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for arm in ARMS.values() for o in r3.training_origins(w, arm.offsets))
    todo = [(str(o.date()), str(r3.block_path(cache, o))) for o in sorted(origins)
            if not r3.block_path(cache, o).exists()]
    print(f"blocks: {len(origins)} needed, {len(todo)} to build", flush=True)
    if not todo:
        return
    with concurrent.futures.ProcessPoolExecutor(jobs, initializer=r3._init_worker, initargs=(stores,)) as pool:
        for done in pool.map(r3._cache_block, todo):
            print("built block", done, flush=True)


def reuse_round3_reference(out: Path, round3_out: Path | None) -> None:
    """The round 3 dense fits use the same data, features, settings and seeds as this round's reference."""
    if round3_out is None:
        return
    for window in r3.WINDOWS:
        for seed in SEEDS:
            source = r3.prediction_path(round3_out, window, "dense", seed)
            target = r3.prediction_path(out, window, REFERENCE, seed)
            if not target.exists():
                shutil.copyfile(source, target)


def training_rows(cache: Path, window: str, arm: Arm) -> pd.DataFrame:
    train = r3.load_blocks(cache, r3.training_origins(window, arm.offsets))
    train = train[(train["Sales"] > 0) & (train["Date"] >= r3.TRAIN_START)].reset_index(drop=True)
    if train["Date"].max() > pd.Timestamp(window):
        raise ValueError("a training target is later than the forecast origin")
    return train


def run_fits(out: Path, cache: Path, features: list[str], threads: int, smoke: bool) -> None:
    for window in WINDOWS:
        hold = r3.load_blocks(cache, [pd.Timestamp(window)])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        for name, arm in ARMS.items():
            pending = [s for s in SEEDS if not r3.prediction_path(out, window, name, s).exists()]
            if not pending:
                continue
            train = training_rows(cache, window, arm)
            trees = arm.trees // 50 if smoke else arm.trees
            for seed in pending:
                pred = r3.fit_predict("holiday" if arm.holiday else "base", train, hold, features, seed, threads, trees)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{window}/{name}/{seed}: non-finite predictions")
                path = r3.prediction_path(out, window, name, seed)
                temporary = path.with_name("tmp_" + path.name)
                hold[[*r3.KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
                temporary.replace(path)
                score = r3.rmspe(hold["Sales"].to_numpy(float), pred)
                print(f"{window} {name:13s} seed {seed} train_rows {len(train)} rmspe {score:.5f}", flush=True)


def score_all(out: Path) -> tuple[dict[str, dict[str, float]], dict[str, dict[int, dict[str, float]]]]:
    """3-seed blend RMSPE by arm and window, and single-seed RMSPE by arm, seed and window."""
    blends: dict[str, dict[str, float]] = {name: {} for name in ARMS}
    singles: dict[str, dict[int, dict[str, float]]] = {name: {s: {} for s in SEEDS} for name in ARMS}
    for window in WINDOWS:
        tables = {(n, s): pd.read_csv(r3.prediction_path(out, window, n, s)) for n in ARMS for s in SEEDS}
        first = tables[(REFERENCE, SEEDS[0])]
        columns = [*r3.KEYS, "Sales", "Horizon"]
        if any(not table[columns].equals(first[columns]) for table in tables.values()):
            raise ValueError(f"{window}: models scored different rows")
        actual = first["Sales"].to_numpy(float)
        for name in ARMS:
            preds = [tables[(name, s)]["Prediction"].to_numpy(float) for s in SEEDS]
            blends[name][window] = r3.rmspe(actual, r3.log_mean(preds))
            for seed, pred in zip(SEEDS, preds):
                singles[name][seed][window] = r3.rmspe(actual, pred)
    return blends, singles


def judge(name: str, blends: dict[str, dict[str, float]],
          singles: dict[str, dict[int, dict[str, float]]]) -> dict[str, object]:
    gains = {w: blends[REFERENCE][w] - blends[name][w] for w in WINDOWS}
    seed_gains = {s: {w: singles[REFERENCE][s][w] - singles[name][s][w] for w in WINDOWS} for s in SEEDS}
    seed_means = {s: float(np.mean(list(g.values()))) for s, g in seed_gains.items()}
    mean_gain = float(np.mean(list(gains.values())))
    if ARMS[name].holiday:
        checks = {
            "fresh_window_gain": gains[FRESH_WINDOW] >= HOLIDAY_FRESH_GATE,
            "every_seed_gains_on_fresh_window": all(g[FRESH_WINDOW] > 0 for g in seed_gains.values()),
            "positive_mean_gain": mean_gain > 0,
            "no_window_harmed": min(gains.values()) >= -HOLIDAY_MAX_HARM,
        }
    else:
        checks = {
            "mean_gain": mean_gain >= GENERAL_GATE,
            "three_windows_improve": sum(g > 0 for g in gains.values()) >= 3,
            "both_summer_windows_improve": all(gains[w] > 0 for w in SUMMER_WINDOWS),
            "every_seed_mean_gain_positive": all(m > 0 for m in seed_means.values()),
        }
    return {"gains": gains, "mean_gain": mean_gain, "mean_gain_by_seed": seed_means,
            "fresh_window_gain_by_seed": {s: g[FRESH_WINDOW] for s, g in seed_gains.items()},
            "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--round3", type=Path, default=None, help="round 3 output folder, to reuse its dense fits")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="60 stores and few trees; not a result")
    args = parser.parse_args()
    if args.smoke and args.round3 is not None:
        parser.error("--smoke cannot reuse full round 3 predictions")
    check_design()
    stores = list(range(1, 61)) if args.smoke else None
    (args.out / "predictions").mkdir(parents=True, exist_ok=True)
    reuse_round3_reference(args.out, args.round3)
    build_missing_blocks(args.cache, args.build_jobs, stores)
    features = r3.make_context(r3.load_raw(stores)).features
    run_fits(args.out, args.cache, features, args.threads, args.smoke)
    blends, singles = score_all(args.out)
    summary = {"smoke_test": args.smoke, "blend_rmspe": blends,
               "results": {name: judge(name, blends, singles) for name in ARMS if name != REFERENCE}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1), flush=True)
    print("ROUND4 COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""Rossmann round 8: do separate LightGBM models for near, middle and far forecast days improve the round 7 blend?

The dense training rows use origins 16 days apart, so a date appears once in each 16-day horizon bucket. The exception
is the end of the history: rows 1-16 days ahead stop 32 days before the window origin, and rows 17-32 days ahead stop
16 days before it. `add_fresh_rows` fills that gap with blocks from 16 and 32 days before the origin, keeping only
targets dated on or before the origin. Every recent date then appears exactly once in each bucket.

Arms (three members each, replacing `full` seeds 4-6 in the six-model LightGBM half of the blend):
  fresh  the `full` model trained on the dense rows plus the fresh rows (tests the gap fix alone)
  spec   three models per member, for days 1-16, 17-32 and 33-48, each trained only on its own bucket of those rows

The reference is the round 7 winner: six `full` models and six `nn` networks, with NN weight 0.3 in log space. Features,
LightGBM settings, weights and the networks do not change.

This design was written after round 7 was scored and after an exploratory look at its errors by forecast distance. That
look showed the network helping at every distance, so blend weights do not vary by distance. All six windows have been
used before. These rules were fixed before any round 8 fit. An arm passes only if:
- its mean TEST-LIKE gain (round 7's definition) is >= 0.0015, at least 4 of 6 windows improve, and both summer
  windows improve;
- its mean gain over the two latest windows is positive;
- each of three replicate pairs (full_i + arm_i against full_i + full_(i+3), both with the networks) has a positive
  mean gain, and the mean all-store score does not get worse.
If both arms pass, use `fresh` unless `spec` has a mean test-like gain at least 0.0005 larger.
LightGBM-only scores by bucket are diagnostics and can never pass.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round4 as r4
import round6 as r6
import round7_nn as r7

WINDOWS = r6.WINDOWS
LATEST_WINDOWS = WINDOWS[-2:]
ARMS = ("fresh", "spec")
MEMBERS = (1, 2, 3)
BUCKET_DAYS = 16
BUCKETS = ((1, 16), (17, 32), (33, 48))
FRESH_OFFSETS = (16, 32)
GATE = 0.0015
SPEC_MARGIN = 0.0005
REFERENCE = tuple(f"full_{m}" for m in r7.NETS)

Fit = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def check_design() -> None:
    r6.check_design()
    covered = [day for low, high in BUCKETS for day in range(low, high + 1)]
    if covered != list(range(1, r3.HORIZON + 1)) or any(h - l + 1 != BUCKET_DAYS for l, h in BUCKETS):
        raise AssertionError("buckets must split the horizon into equal parts without gaps or overlaps")


def fresh_origins(window: str) -> list[pd.Timestamp]:
    return [pd.Timestamp(window) - pd.Timedelta(days=offset) for offset in FRESH_OFFSETS]


def build_fresh_blocks(cache: Path, jobs: int) -> None:
    origins = sorted({origin for window in WINDOWS for origin in fresh_origins(window)})
    todo = [(str(o.date()), str(r3.block_path(cache, o))) for o in origins if not r3.block_path(cache, o).exists()]
    print(f"fresh blocks: {len(origins)} needed, {len(todo)} to build", flush=True)
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=r3._init_worker, initargs=(None,)) as pool:
            for done in pool.map(r3._cache_block, todo):
                print("built block", done, flush=True)


def add_fresh_rows(dense: pd.DataFrame, fresh: pd.DataFrame, window: str) -> pd.DataFrame:
    """Dense rows plus fresh rows dated up to the window origin, checked for leaks, duplicates and gaps."""
    origin = pd.Timestamp(window)
    usable = fresh[(fresh["Sales"] > 0) & (fresh["Date"] <= origin)]
    rows = pd.concat([dense, usable], ignore_index=True)
    if rows["Date"].max() > origin:
        raise ValueError(f"{window}: a training target is later than the forecast origin")
    labelled = rows[r3.KEYS].assign(Bucket=(rows["Horizon"].astype(int) - 1) // BUCKET_DAYS)
    if labelled.duplicated().any():
        raise ValueError(f"{window}: a date appears twice in one bucket")
    recent = labelled[labelled["Date"] > origin - pd.Timedelta(days=r3.HORIZON)]
    if not recent.groupby(r3.KEYS).size().eq(len(BUCKETS)).all():
        raise ValueError(f"{window}: a recent date is missing from a bucket")
    return rows


def predict_by_bucket(rows: pd.DataFrame, hold: pd.DataFrame, fit: Fit) -> np.ndarray:
    """Fit one model per bucket, predict only that bucket's rows, and return predictions in `hold` row order."""
    parts = []
    for low, high in BUCKETS:
        scored = hold[hold["Horizon"].between(low, high)]
        parts.append(pd.Series(fit(rows[rows["Horizon"].between(low, high)], scored), index=scored.index))
    combined = pd.concat(parts)
    if len(combined) != len(hold) or combined.index.duplicated().any():
        raise ValueError("buckets did not cover every scored row exactly once")
    return combined.reindex(hold.index).to_numpy(float)


def run_fits(out: Path, cache: Path, features: list[str], threads: int, trees: int) -> None:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        pending = [(a, m) for a in ARMS for m in MEMBERS if not r3.prediction_path(out, window, a, m).exists()]
        if not pending:
            continue
        rows = add_fresh_rows(r4.training_rows(cache, window, r6.DENSE),
                              r3.load_blocks(cache, fresh_origins(window)), window)
        hold = r3.load_blocks(cache, [pd.Timestamp(window)])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        for arm, member in pending:
            def fit(train: pd.DataFrame, scored: pd.DataFrame, seed: int = member) -> np.ndarray:
                return r3.fit_predict("base", train, scored, features, seed, threads, trees)

            pred = predict_by_bucket(rows, hold, fit) if arm == "spec" else fit(rows, hold)
            if not np.isfinite(pred).all():
                raise ValueError(f"{window}/{arm}/{member}: non-finite predictions")
            path = r3.prediction_path(out, window, arm, member)
            temporary = path.with_name("tmp_" + path.name)
            hold[[*r3.KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
            temporary.replace(path)
            score = r3.rmspe(hold["Sales"].to_numpy(float), pred)
            print(f"{window} {arm:5s} member {member} train_rows {len(rows)} rmspe {score:.5f}", flush=True)


def self_test() -> None:
    """Predictions must come from the matching bucket and keep row order; leaks and gaps must be rejected."""
    hold = pd.DataFrame({"Horizon": [48, 1, 17, 16, 33, 32]})
    rows = pd.DataFrame({"Horizon": range(1, 49)})
    got = predict_by_bucket(rows, hold, lambda train, scored: np.full(len(scored), train["Horizon"].min()))
    if got.tolist() != [33, 1, 17, 1, 33, 17]:
        raise AssertionError("bucket predictions are wrong or out of order")

    window, origin = "2014-06-13", pd.Timestamp("2014-06-13")

    def block(start: pd.Timestamp) -> pd.DataFrame:
        days = range(1, r3.HORIZON + 1)
        return pd.DataFrame({"Store": 1, "Date": [start + pd.Timedelta(days=d) for d in days], "Sales": 100.0,
                             "Horizon": list(days)})

    dense = pd.concat([block(o) for o in r3.training_origins(window, r6.DENSE.offsets)], ignore_index=True)
    fresh = pd.concat([block(o) for o in fresh_origins(window)], ignore_index=True)
    result = add_fresh_rows(dense, fresh, window)
    if len(result) != len(dense) + 48 or result["Date"].max() != origin:
        raise AssertionError("fresh rows were not limited to dates up to the origin")
    for bad_dense, bad_fresh in ((dense, fresh.iloc[:0]), (pd.concat([dense, dense.tail(1)]), fresh)):
        try:
            add_fresh_rows(bad_dense, bad_fresh, window)
        except ValueError:
            continue
        raise AssertionError("a gap or duplicate was not rejected")
    print("SELF TEST PASSED", flush=True)


def load_window(window: str, full_out: Path, nn_out: Path, out: Path, test_like: pd.DataFrame) -> pd.DataFrame:
    frame = r7.load_window(window, full_out, nn_out, test_like)
    keys = [*r3.KEYS, "Sales", "Horizon"]
    for arm in ARMS:
        for member in MEMBERS:
            part = pd.read_csv(r3.prediction_path(out, window, arm, member)).astype({"Sales": float})
            joined = frame.merge(part.rename(columns={"Prediction": f"{arm}_{member}"}), on=keys, how="inner",
                                 validate="one_to_one")
            if len(joined) != len(part) or len(joined) != len(frame):
                raise ValueError(f"{window}/{arm}/{member}: scored rows or targets differ")
            frame = joined
    return frame


def blend(frame: pd.DataFrame, lightgbm: tuple[str, ...]) -> np.ndarray:
    """The given LightGBM columns and all six networks, combined with round 7's fixed weight."""
    trees = np.log1p(r3.log_mean([frame[c].to_numpy() for c in lightgbm]))
    networks = np.log1p(r3.log_mean([frame[f"nn_{n}"].to_numpy() for n in r7.NETS]))
    return np.expm1((1.0 - r7.NN_WEIGHT) * trees + r7.NN_WEIGHT * networks)


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    candidate = (*(f"full_{m}" for m in MEMBERS), *(f"{arm}_{m}" for m in MEMBERS))

    def gains(columns: tuple[str, ...], reference: tuple[str, ...], only_test_like: bool) -> dict[str, float]:
        scored = {w: f[f["TestLike"]] if only_test_like else f for w, f in frames.items()}
        return {w: r3.rmspe(f["Sales"].to_numpy(), blend(f, reference))
                - r3.rmspe(f["Sales"].to_numpy(), blend(f, columns)) for w, f in scored.items()}

    def mean(values: dict[str, float]) -> float:
        return float(np.mean(list(values.values())))

    main_gains, all_store = gains(candidate, REFERENCE, True), gains(candidate, REFERENCE, False)
    pairs = [mean(gains((f"full_{m}", f"{arm}_{m}"), (f"full_{m}", f"full_{m + 3}"), True)) for m in MEMBERS]
    latest = float(np.mean([main_gains[w] for w in LATEST_WINDOWS]))
    checks = {
        "mean_test_like_gain": mean(main_gains) >= GATE,
        "four_windows_improve": sum(g > 0 for g in main_gains.values()) >= 4,
        "both_summer_windows_improve": all(main_gains[w] > 0 for w in r6.SUMMER_WINDOWS),
        "latest_windows_mean_gain_positive": latest > 0,
        "every_pair_gains": all(g > 0 for g in pairs),
        "all_store_mean_not_worse": mean(all_store) >= 0,
    }
    by_bucket = {}
    for low, high in BUCKETS:
        parts = [f[f["TestLike"] & f["Horizon"].between(low, high)] for f in frames.values()]
        by_bucket[f"{low}-{high}"] = {
            kind: float(np.mean([r3.rmspe(p["Sales"].to_numpy(),
                                          r3.log_mean([p[f"{kind}_{m}"].to_numpy() for m in MEMBERS])) for p in parts]))
            for kind in ("full", arm)}
    return {"test_like_gains": main_gains, "mean_test_like_gain": mean(main_gains), "all_store_gains": all_store,
            "mean_all_store_gain": mean(all_store), "latest_windows_mean_gain": latest, "pair_mean_gains": pairs,
            "diagnostic_lightgbm_only_rmspe_by_bucket": by_bucket,
            "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values()))}


def summarise(out: Path, full_out: Path, nn_out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    frames = {w: load_window(w, full_out, nn_out, out, test_like) for w in WINDOWS}
    results = {arm: judge(arm, frames) for arm in ARMS}
    passed = [arm for arm in ARMS if results[arm]["PASS"]]
    chosen = passed[0] if passed else None
    if len(passed) == 2:
        difference = results["spec"]["mean_test_like_gain"] - results["fresh"]["mean_test_like_gain"]
        chosen = "spec" if difference >= SPEC_MARGIN else "fresh"
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "results": results, "chosen": chosen}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="output folder; not needed for --self-test")
    parser.add_argument("--cache", type=Path, help="round 6 block cache; the missing fresh blocks are added to it")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="20 trees per model; not a result")
    parser.add_argument("--summarise-only", action="store_true")
    parser.add_argument("--full", type=Path, help="round 6 output folder that holds the `full` predictions")
    parser.add_argument("--nn", type=Path, help="round 7 output folder")
    parser.add_argument("--test-csv", type=Path, help="real test.csv, used only for its list of stores")
    args = parser.parse_args()
    check_design()
    if args.self_test:
        self_test()
        return
    if args.out is None:
        parser.error("--out is required")
    if args.summarise_only:
        if args.full is None or args.nn is None or args.test_csv is None:
            parser.error("--summarise-only needs --full, --nn and --test-csv")
        summary = summarise(args.out, args.full, args.nn, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
        print("ROUND8 SUMMARY COMPLETE", flush=True)
        return
    if args.cache is None:
        parser.error("--cache is required")
    build_fresh_blocks(args.cache, args.build_jobs)
    features = r3.make_context(r3.load_raw()).features
    run_fits(args.out, args.cache, features, args.threads, r6.SMOKE_TREES if args.smoke else r6.LGB_TREES)
    print("ROUND8 FITS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

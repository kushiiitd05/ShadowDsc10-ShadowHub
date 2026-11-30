"""Rossmann round 9: do rolling/growth features or special-day features improve the round 7 blend?

Arms (three members each, replacing `full` seeds 4-6 in the six-model LightGBM half of the blend):
  events  the `full` model plus 4 Carnival, Easter and public-holiday features
  growth  the `full` model plus 10 rolling and year-over-year growth features
  both    the `full` model plus all 14 features
`round9_features.py` defines every feature. Training rows, LightGBM settings, the six networks and the 0.3 network
weight do not change. The reference is the round 7 winner (six `full` models and six `nn` networks).

Judged on CLEAN rows: round 7's test-like rows without Carnival week (Thursday to Ash Wednesday) and 3 October. The real
test (1 August to 17 September) contains neither. Without this rule, the Carnival features could pass by improving days
that the test does not have. This rule was added after an error analysis showed those days dominate two windows, and
the events arm was proposed for the same reason. All six windows have been used before.

Rules fixed before any round 9 fit. An arm passes only if:
- its mean CLEAN gain is >= 0.0015, at least 4 of 6 windows improve, and both summer windows improve;
- its mean gain over the two latest windows is positive;
- each of three replicate pairs (full_i + arm_i against full_i + full_(i+3), both with the networks) has a positive
  mean CLEAN gain, and the mean score over all rows (all stores and all dates) does not get worse.
If several arms pass, start with the first in the order events, growth, both. Move to a later arm only if its mean
CLEAN gain is at least 0.0005 larger. Scores that include the special days are diagnostics and can never pass.
If round 8 changes the training rows, test any winning arm on the new rows before using it.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round4 as r4
import round6 as r6
import round7_nn as r7
import round8 as r8
import round9_features as rf

WINDOWS = r6.WINDOWS
ARMS: dict[str, tuple[str, ...]] = {
    "events": rf.EVENT_COLUMNS, "growth": rf.GROWTH_COLUMNS, "both": (*rf.GROWTH_COLUMNS, *rf.EVENT_COLUMNS)}
MEMBERS = r8.MEMBERS
GATE = 0.0015
COMPLEXITY_MARGIN = 0.0005
CARNIVAL_WEEK = (-4, 2)
JOIN_KEYS = [*r3.KEYS, "Horizon"]


def load_states() -> pd.DataFrame:
    return pd.read_csv(r3.ROOT / "external" / "store_states.csv")[["Store", "State"]]


def extra_path(folder: Path, origin: pd.Timestamp) -> Path:
    return folder / f"extra_{origin.date()}.pkl"


_DATA: tuple[pd.DataFrame, pd.DataFrame] | None = None


def _init_worker() -> None:
    global _DATA
    _DATA = (r7.load_raw(), load_states())


def _build(job: tuple[str, str]) -> str:
    text, path = job
    if _DATA is None:
        raise RuntimeError("worker was not initialised")
    raw, states = _DATA
    origin = pd.Timestamp(text)
    temporary = Path(path + ".tmp")
    rf.build_extra(raw, rf.query_rows(raw, origin), states, origin).to_pickle(temporary)
    temporary.replace(path)
    return text


def build_extras(folder: Path, jobs: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for o in r3.training_origins(w, r6.DENSE.offsets))
    todo = [(str(o.date()), str(extra_path(folder, o))) for o in sorted(origins) if not extra_path(folder, o).exists()]
    print(f"extra tables: {len(origins)} needed, {len(todo)} to build", flush=True)
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
            for _ in pool.map(_build, todo):
                pass
    print("extra tables ready", flush=True)


def add_extras(frame: pd.DataFrame, folder: Path, origins: list[pd.Timestamp]) -> pd.DataFrame:
    """Join by store, date and horizon, which together identify the origin; every row must match exactly once."""
    extras = pd.concat([pd.read_pickle(extra_path(folder, o)) for o in origins], ignore_index=True)
    merged = frame.merge(extras.assign(Matched=True), on=JOIN_KEYS, how="left", validate="one_to_one")
    if len(merged) != len(frame) or not merged["Matched"].eq(True).all():
        raise ValueError("some rows have no extra features")
    return merged.drop(columns="Matched")


def run_fits(out: Path, cache: Path, extra: Path, features: list[str], threads: int, trees: int) -> None:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        pending = [(a, m) for a in ARMS for m in MEMBERS if not r3.prediction_path(out, window, a, m).exists()]
        if not pending:
            continue
        origin = pd.Timestamp(window)
        rows = add_extras(r4.training_rows(cache, window, r6.DENSE), extra,
                          r3.training_origins(window, r6.DENSE.offsets))
        if rows["Date"].max() > origin:
            raise ValueError(f"{window}: a training target is later than the forecast origin")
        hold = r3.load_blocks(cache, [origin])
        hold = add_extras(hold[hold["Sales"] > 0].reset_index(drop=True), extra, [origin])
        for arm, member in pending:
            pred = r3.fit_predict("base", rows, hold, [*features, *ARMS[arm]], member, threads, trees)
            if not np.isfinite(pred).all():
                raise ValueError(f"{window}/{arm}/{member}: non-finite predictions")
            path = r3.prediction_path(out, window, arm, member)
            temporary = path.with_name("tmp_" + path.name)
            hold[[*r3.KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
            temporary.replace(path)
            score = r3.rmspe(hold["Sales"].to_numpy(float), pred)
            print(f"{window} {arm:6s} member {member} train_rows {len(rows)} rmspe {score:.5f}", flush=True)


def special_days(dates: pd.Series) -> pd.Series:
    """Carnival week and 3 October; the real test period contains neither."""
    parsed = pd.to_datetime(dates)
    return rf.rose_monday_offset(parsed).between(*CARNIVAL_WEEK) | (parsed.dt.month.eq(10) & parsed.dt.day.eq(3))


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
    return frame.assign(Clean=frame["TestLike"] & ~special_days(frame["Date"]))


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    candidate = (*(f"full_{m}" for m in MEMBERS), *(f"{arm}_{m}" for m in MEMBERS))

    def gains(columns: tuple[str, ...], reference: tuple[str, ...], mask: str | None) -> dict[str, float]:
        scored = {w: f if mask is None else f[f[mask]] for w, f in frames.items()}
        return {w: r3.rmspe(f["Sales"].to_numpy(), r8.blend(f, reference))
                - r3.rmspe(f["Sales"].to_numpy(), r8.blend(f, columns)) for w, f in scored.items()}

    def mean(values: dict[str, float]) -> float:
        return float(np.mean(list(values.values())))

    clean = gains(candidate, r8.REFERENCE, "Clean")
    all_rows = gains(candidate, r8.REFERENCE, None)
    pairs = [mean(gains((f"full_{m}", f"{arm}_{m}"), (f"full_{m}", f"full_{m + 3}"), "Clean")) for m in MEMBERS]
    latest = float(np.mean([clean[w] for w in r8.LATEST_WINDOWS]))
    checks = {
        "mean_clean_gain": mean(clean) >= GATE,
        "four_windows_improve": sum(g > 0 for g in clean.values()) >= 4,
        "both_summer_windows_improve": all(clean[w] > 0 for w in r6.SUMMER_WINDOWS),
        "latest_windows_mean_gain_positive": latest > 0,
        "every_pair_gains": all(g > 0 for g in pairs),
        "all_rows_mean_not_worse": mean(all_rows) >= 0,
    }
    with_special = gains(candidate, r8.REFERENCE, "TestLike")
    lightgbm_only = {kind: float(np.mean([
        r3.rmspe(f.loc[f["Clean"], "Sales"].to_numpy(),
                 r3.log_mean([f.loc[f["Clean"], f"{kind}_{m}"].to_numpy() for m in MEMBERS]))
        for f in frames.values()])) for kind in ("full", arm)}
    return {"clean_gains": clean, "mean_clean_gain": mean(clean), "all_rows_gains": all_rows,
            "mean_all_rows_gain": mean(all_rows), "latest_windows_mean_gain": latest, "pair_mean_gains": pairs,
            "diagnostic_gains_with_special_days": with_special,
            "diagnostic_lightgbm_only_clean_rmspe": lightgbm_only,
            "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values()))}


def choose(results: dict[str, dict[str, object]]) -> str | None:
    chosen: str | None = None
    for arm in ARMS:
        if not results[arm]["PASS"]:
            continue
        if chosen is None or (float(results[arm]["mean_clean_gain"])
                              >= float(results[chosen]["mean_clean_gain"]) + COMPLEXITY_MARGIN):
            chosen = arm
    return chosen


def summarise(out: Path, full_out: Path, nn_out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    frames = {w: load_window(w, full_out, nn_out, out, test_like) for w in WINDOWS}
    results = {arm: judge(arm, frames) for arm in ARMS}
    rows = {w: {"test_like": int(f["TestLike"].sum()), "clean": int(f["Clean"].sum())} for w, f in frames.items()}
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "rows": rows, "results": results, "chosen": choose(results)}


def self_test() -> None:
    dates = pd.Series(["2015-02-11", "2015-02-12", "2015-02-18", "2015-02-19", "2014-10-03", "2015-08-15"])
    if special_days(dates).tolist() != [False, True, True, False, True, False]:
        raise AssertionError("special days are wrong")
    if special_days(pd.Series(pd.date_range("2015-08-01", "2015-09-17").astype(str))).any():
        raise AssertionError("the real test period must not contain an excluded day")
    made_up = {"events": (True, 0.0020), "growth": (True, 0.0024), "both": (True, 0.0026)}
    results = {arm: {"PASS": passed, "mean_clean_gain": gain} for arm, (passed, gain) in made_up.items()}
    if choose(results) != "both" or choose({**results, "both": {"PASS": False, "mean_clean_gain": 1.0}}) != "events":
        raise AssertionError("the arm choice rule is wrong")
    rf.self_test(r7.load_raw(), load_states())
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="output folder; not needed for --self-test")
    parser.add_argument("--cache", type=Path, help="existing round 6 block cache (read only)")
    parser.add_argument("--extra", type=Path, help="folder for the new feature tables")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="20 trees per model; not a result")
    parser.add_argument("--summarise-only", action="store_true")
    parser.add_argument("--full", type=Path, help="round 6 output folder that holds the `full` predictions")
    parser.add_argument("--nn", type=Path, help="round 7 output folder")
    parser.add_argument("--test-csv", type=Path, help="real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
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
        print("ROUND9 SUMMARY COMPLETE", flush=True)
        return
    if args.cache is None or args.extra is None:
        parser.error("--cache and --extra are required")
    build_extras(args.extra, args.build_jobs)
    features = r3.make_context(r3.load_raw()).features
    run_fits(args.out, args.cache, args.extra, features, args.threads, r6.SMOKE_TREES if args.smoke else r6.LGB_TREES)
    print("ROUND9 FITS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

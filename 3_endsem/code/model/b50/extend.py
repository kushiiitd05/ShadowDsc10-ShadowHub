"""Run the unchanged R1 recipe on folds 1 and 5 (`extra`) and on the test window (`final`). Rules: RULES_FINAL.md.

best.py and recipe/ do not change; this file only sets which origins they use and a separate work folder. In `final`,
orders_test.csv supplies the schedule. Its sales and customers are zero placeholders, and the leak test changes them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import best
import convert

HERE = Path(__file__).resolve().parent
ORIGINS: dict[str, dict] = {"extra": {1: "2015-01-02", 5: "2014-06-19"}, "final": {"test": "2015-06-19"}}
TEST_END, TEST_ROWS, OPEN_TEST_ROWS = pd.Timestamp("2015-07-31"), 46830, 40282
ARM = "R1"


def configure(mode: str) -> None:
    best.FOLDS = ORIGINS[mode]
    best.HERE = HERE / "work" / mode
    if mode == "final":
        best.r3.LAST_DEV_DATE = TEST_END


def prepare(mode: str, raw_folder: Path) -> None:
    target = best.HERE / "arms" / ARM
    target.parent.mkdir(parents=True)
    source = HERE / "arms" / ARM
    if mode == "extra":
        target.symlink_to(source)
        return
    (target / "data").mkdir(parents=True)
    (target / "external").symlink_to(source / "external")
    (target / "data" / "store.csv").symlink_to(source / "data" / "store.csv")
    history = pd.read_csv(source / "data" / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    test = pd.read_csv(raw_folder / "orders_test.csv", parse_dates=["Date"])
    if "OrderVolume" in test or len(test) != TEST_ROWS or test["Date"].min() != best.LAST_DATE + pd.Timedelta(days=1) \
            or test["Date"].max() != TEST_END or history["Date"].max() != best.LAST_DATE:
        raise ValueError("the history or orders_test.csv is not the expected file")
    rows = test.assign(OrderVolume=0, AppSessions=0).rename(columns=convert.ORDER_COLUMNS)
    rows = rows.assign(StateHoliday=convert.recode(rows["StateHoliday"], convert.HOLIDAYS))[list(history.columns)]
    pd.concat([history, rows], ignore_index=True).to_csv(target / "data" / "train.csv", index=False)


def self_test(mode: str) -> None:
    best.use_arm(ARM)
    if best.r7.HORIZON != pd.Timedelta(days=best.HORIZON_DAYS) or best.r3.HORIZON != best.HORIZON_DAYS:
        raise AssertionError("the horizon is wrong")
    raw = best.r3.load_raw()
    best.feature_names(best.r3.make_context(raw))
    for text in best.FOLDS.values():
        origins = best.r3.training_origins(text, best.OFFSETS)
        if max(origins) + pd.Timedelta(days=best.HORIZON_DAYS) != pd.Timestamp(text):
            raise AssertionError(f"{text}: wrong training origins")
        best.check_no_leak(text)
        rows = len(best.open_rows(raw, pd.Timestamp(text)))
        if mode == "final" and rows != OPEN_TEST_ROWS:
            raise AssertionError(f"expected {OPEN_TEST_ROWS} open test rows, found {rows}")
        print(f"{mode} {text}: leak test passed, {len(origins)} training origins, {rows} open rows", flush=True)
    print(f"{mode}: SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "self-test", "tables", "trees", "nets"))
    parser.add_argument("--mode", choices=tuple(ORIGINS), required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    configure(args.mode)
    out, folds = HERE / f"predictions_{args.mode}", list(best.FOLDS)
    if args.step == "prepare":
        if args.raw is None:
            parser.error("prepare needs --raw")
        prepare(args.mode, args.raw)
    elif args.step == "self-test":
        self_test(args.mode)
    elif args.step == "tables":
        best.build_tables(ARM, args.jobs)
    elif args.step == "trees":
        best.run_trees(ARM, out, args.threads, folds, best.MEMBERS, best.r6.LGB_TREES)
    else:
        best.run_nets(ARM, out, args.device, folds, best.MEMBERS, best.r7.EPOCHS)
    print(f"{args.mode} {args.step} COMPLETE", flush=True)


if __name__ == "__main__":
    main()

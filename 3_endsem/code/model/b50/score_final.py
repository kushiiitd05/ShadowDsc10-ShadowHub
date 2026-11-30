"""Score R1 and the fixed 50/50 blend on five folds with RULES_FINAL.md, then write test forecasts. Nothing is uploaded."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score as sc

FOLDS = (1, 2, 3, 4, 5)
OLD_FOLDS, SUMMER, WINTER = (2, 3, 4), 5, 1
ROWS = {1: 46830, 2: 46830, 3: 46830, 4: 46830, 5: 39270}
EXPECTED = {1: 0.130248, 2: 0.114092, 3: 0.107308, 4: 0.099851, 5: 0.173733}
SUMMER_GATE, WINTER_LIMIT, OLD_GATE, MARGIN, MIN_FOLDS = 0.0012, -0.0020, 0.0020, 0.0010, 3
SPECIAL = (("2015-02-12", "2015-02-18"), ("2015-03-29", "2015-04-12"))
HOLIDAY_DAYS = 3
K = ["fold", "Store", "Date"]
Scores = dict[int, float]


def read_oof(path: Path, name: str) -> pd.DataFrame:
    table = pd.read_csv(path).rename(columns={"HubID": "Store", "pred": name})
    return table.assign(Date=table["Date"].str.slice(0, 10))


def load_reference(oof: Path) -> pd.DataFrame:
    parts = []
    for tag, tabs in (("f1-4", ("tabpfn_mix_f1-4_server",)), ("f5", ("tabpfn365_f5", "tabpfn730_f5"))):
        members = [(f"h{s}", oof / f"hp17_fix1000_{tag}_s{s}.csv.gz") for s in sc.HP17_SEEDS]
        members += [(f"t{i}", oof / f"{name}.csv.gz") for i, name in enumerate(tabs)]
        tab_rows = read_oof(members[-1][1], "pred_tab")[K]
        frame = tab_rows.merge(read_oof(members[0][1], "unused")[[*K, "IsOpen", "ActualOrderVolume"]], on=K, how="left",
                               validate="one_to_one")
        for name, path in members:
            frame = frame.merge(read_oof(path, name)[[*K, name]], on=K, how="left", validate="one_to_one")
        if frame.isna().any().any():
            raise ValueError(f"{tag}: the frozen forecasts are incomplete")
        logs = ((1 - sc.TABPFN_WEIGHT) * sc.log_mean(frame, [n for n, _ in members if n.startswith("h")])
                + sc.TABPFN_WEIGHT * sc.log_mean(frame, [n for n, _ in members if n.startswith("t")]))
        frame = frame.assign(Frozen=np.where(frame["IsOpen"].eq(1), np.expm1(logs), 0.0))
        parts.append(frame.rename(columns={"ActualOrderVolume": "Actual"})[[*K, "IsOpen", "Actual", "Frozen"]])
    result = pd.concat(parts, ignore_index=True)
    for fold in FOLDS:
        part = result[result["fold"] == fold]
        found = sc.rmsle(part["Actual"].to_numpy(float), part["Frozen"].to_numpy(float))
        if len(part) != ROWS[fold] or abs(found - EXPECTED[fold]) > 1e-6:
            raise ValueError(f"fold {fold}: the frozen blend was not reproduced ({len(part)} rows, {found:.6f})")
    return result


def add_r1(frame: pd.DataFrame, old: Path, extra: Path) -> pd.DataFrame:
    for kind in ("lgb", "net"):
        for m in sc.MEMBERS:
            name = f"R1_{kind}_{m}"
            table = pd.concat([pd.read_csv((old if k in OLD_FOLDS else extra) / "R1" / f"fold{k}_{kind}_{m}.csv.gz")
                               .assign(fold=k) for k in FOLDS]).rename(columns={"Prediction": name})
            table = table.assign(Date=table["Date"].astype(str).str.slice(0, 10))
            frame = frame.merge(table, on=K, how="left", validate="one_to_one")
            if not frame[name].notna().equals(frame["IsOpen"].eq(1)):
                raise ValueError(f"{name}: forecasts do not match the open rows")
            frame = frame.assign(**{name: frame[name].fillna(0.0)})
    for label, weight in (("R1", sc.NET_WEIGHT), ("R1_trees_only", 0.0), ("R1_nets_only", 1.0)):
        frame = frame.assign(**{label: sc.blend(frame, "R1", sc.MEMBERS, sc.MEMBERS, weight)})
    return frame.assign(B50=np.expm1(sc.log_mean(frame, ["Frozen", "R1"])))


def day_masks(frame: pd.DataFrame, raw: pd.DataFrame) -> dict[str, np.ndarray]:
    dates = pd.to_datetime(frame["Date"])
    special = np.zeros(len(frame), dtype=bool)
    for start, end in SPECIAL:
        special |= dates.between(start, end).to_numpy()
    for day in pd.to_datetime(raw.loc[raw["RegionalHoliday"] != 0, "Date"].unique()):
        special |= (dates - day).dt.days.abs().le(HOLIDAY_DAYS).to_numpy()
    school = frame[["Store", "Date"]].merge(raw, on=["Store", "Date"], how="left", validate="many_to_one")
    if school["SchoolClosureFlag"].isna().any():
        raise ValueError("a scored row is missing from the raw data")
    selling = (frame["IsOpen"].eq(1) & frame["Actual"].gt(0)).to_numpy()
    closed_school = school["SchoolClosureFlag"].eq(1).to_numpy()
    return {"all_rows": np.ones(len(frame), dtype=bool), "with_sales": selling, "ordinary": selling & ~special,
            "holiday_periods": selling & special, "ordinary_school": selling & ~special & closed_school}


def scores(frame: pd.DataFrame, column: str, mask: np.ndarray) -> Scores:
    result = {}
    for fold in FOLDS:
        rows = mask & frame["fold"].eq(fold).to_numpy()
        if rows.any():
            result[fold] = sc.rmsle(frame["Actual"].to_numpy(float)[rows], frame[column].to_numpy(float)[rows])
    return result


def make_checks(all_rows: Scores, with_sales: Scores, ordinary: Scores) -> dict[str, bool]:
    return {"fold5_summer": with_sales[SUMMER] >= SUMMER_GATE and all_rows[SUMMER] > 0,
            "ordinary_days": float(np.mean([ordinary[k] for k in FOLDS])) > 0
            and sum(ordinary[k] > 0 for k in FOLDS) >= MIN_FOLDS,
            "fold1_not_much_worse": all_rows[WINTER] >= WINTER_LIMIT,
            "folds_2_4_mean_gain": float(np.mean([all_rows[k] for k in OLD_FOLDS])) >= OLD_GATE}


def choose(passed: dict[str, bool], ordinary_mean: dict[str, float]) -> str:
    if passed["B50"] and passed["R1"]:
        return "R1" if ordinary_mean["R1"] >= ordinary_mean["B50"] + MARGIN else "B50"
    return next((name for name in ("B50", "R1") if passed[name]), "Frozen")


def summarise(oof: Path, raw_csv: Path, old: Path, extra: Path) -> dict[str, object]:
    raw = pd.read_csv(raw_csv, usecols=["HubID", "Date", "RegionalHoliday", "SchoolClosureFlag"], low_memory=False)
    raw = raw.rename(columns={"HubID": "Store"}).assign(Date=raw["Date"].astype(str).str.slice(0, 10))
    frame = add_r1(load_reference(oof), old, extra)
    masks = day_masks(frame, raw)
    columns = ("Frozen", "R1", "B50", "R1_trees_only", "R1_nets_only")
    table = {name: {c: scores(frame, c, mask) for c in columns} for name, mask in masks.items()}
    counts = {name: {k: int((mask & frame["fold"].eq(k).to_numpy()).sum()) for k in FOLDS}
              for name, mask in masks.items()}
    gains = {c: {name: {k: table[name]["Frozen"][k] - table[name][c][k] for k in table[name][c]} for name in masks}
             for c in ("R1", "B50")}
    checks = {c: make_checks(g["all_rows"], g["with_sales"], g["ordinary"]) for c, g in gains.items()}
    passed = {c: all(v.values()) for c, v in checks.items()}
    ordinary_mean = {c: float(np.mean([g["ordinary"][k] for k in FOLDS])) for c, g in gains.items()}
    return {"rows": counts, "rmsle": table, "gains_over_frozen": gains, "ordinary_mean_gain": ordinary_mean,
            "checks": checks, "PASS": passed, "recommendation": choose(passed, ordinary_mean)}


def write_forecasts(test_csv: Path, frozen_csv: Path, final: Path, out: Path) -> dict[str, object]:
    test, frozen = pd.read_csv(test_csv), pd.read_csv(frozen_csv)
    if not frozen["Id"].equals(test["Id"]):
        raise ValueError("the frozen forecast is not in test-file order")
    frame = test.rename(columns={"HubID": "Store"}).assign(Date=test["Date"].str.slice(0, 10), Frozen=frozen["OrderVolume"])
    open_rows = frame["IsOpen"].eq(1)
    for kind in ("lgb", "net"):
        for m in sc.MEMBERS:
            name = f"R1_{kind}_{m}"
            part = pd.read_csv(final / "R1" / f"foldtest_{kind}_{m}.csv.gz").rename(columns={"Prediction": name})
            part = part.assign(Date=part["Date"].astype(str).str.slice(0, 10))
            frame = frame.merge(part, on=["Store", "Date"], how="left", validate="one_to_one")
            if len(part) != int(open_rows.sum()) or not frame[name].notna().equals(open_rows):
                raise ValueError(f"{name}: forecasts do not match the open test rows")
            frame = frame.assign(**{name: frame[name].fillna(0.0)})
    frame = frame.assign(R1=sc.blend(frame, "R1", sc.MEMBERS, sc.MEMBERS, sc.NET_WEIGHT))
    frame = frame.assign(B50=np.expm1(sc.log_mean(frame, ["Frozen", "R1"])))
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ("R1", "B50"):
        values = frame[name].to_numpy(float)
        if not np.isfinite(values).all() or (values[open_rows] <= 0).any() or (values[~open_rows] != 0).any():
            raise ValueError(f"{name}: invalid forecast")
        path = out / f"dsc10_{name}_NOT_UPLOADED.csv"
        pd.DataFrame({"Id": frame["Id"], "OrderVolume": values}).to_csv(path, index=False)
        change = np.log1p(values[open_rows]) - np.log1p(frame.loc[open_rows, "Frozen"].to_numpy(float))
        result[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(frame),
                        "mean_log_change_from_frozen": float(change.mean()),
                        "rms_log_change_from_frozen": float(np.sqrt(np.mean(change ** 2)))}
    return result


def self_test(oof: Path) -> None:
    good = {k: 0.0021 for k in FOLDS}
    if not all(make_checks(good, good, good).values()):
        raise AssertionError("a good result was rejected")
    bad = {"fold5_summer": make_checks(good, {**good, 5: 0.0011}, good),
           "ordinary_days": make_checks(good, good, {1: 0.02, 2: 0.02, 3: -0.001, 4: -0.001, 5: -0.001}),
           "fold1_not_much_worse": make_checks({**good, 1: -0.0021}, good, good),
           "folds_2_4_mean_gain": make_checks({**good, 2: 0.0017}, good, good)}
    if any(checks[name] for name, checks in bad.items()):
        raise AssertionError("a bad result was accepted")
    both = {"R1": True, "B50": True}
    if (choose(both, {"R1": 0.0015, "B50": 0.001}), choose(both, {"R1": 0.003, "B50": 0.001}),
            choose({"R1": False, "B50": False}, {})) != ("B50", "R1", "Frozen"):
        raise AssertionError("the choice rule is wrong")
    load_reference(oof)
    print("FINAL SCORING SELF TEST PASSED (frozen blend reproduced on all five folds)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("self-test", "summarise"))
    parser.add_argument("--oof", type=Path, required=True)
    for name in ("raw", "frozen", "old", "extra", "final", "out"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.step == "self-test":
        self_test(args.oof)
        return
    summary = summarise(args.oof, args.raw / "orders_train.csv", args.old, args.extra)
    summary = {**summary, "test_forecasts": write_forecasts(args.raw / "orders_test.csv", args.frozen, args.final,
                                                            args.out)}
    (args.out / "summary_final.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

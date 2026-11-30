"""Score DSC10 R1 and R2 against the frozen out-of-fold blend, using the rules in RULES.md. Nothing is fitted here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = (2, 3, 4)
LATEST_FOLD = 4
ROWS_PER_FOLD = 46830
MEMBERS = (1, 2, 3, 4, 5, 6)
NET_WEIGHT = 0.3
TABPFN_WEIGHT = 0.2
HP17_SEEDS = (20260807, 20260808, 20260809)
KEYS = ["Store", "Date"]
# Frozen blend RMSLE over all rows, calculated before any R1/R2 fit; a different value means the reference is wrong.
EXPECTED_REFERENCE = {2: 0.114092, 3: 0.107308, 4: 0.099851}
GATE = 0.0020
HINDSIGHT_GATE = 0.0012
MIN_FOLDS = 2
# Three smaller blends: (LightGBM seeds, network seeds)
PAIRS = (((1, 4), (1, 2)), ((2, 5), (3, 4)), ((3, 6), (5, 6)))

Scores = dict[int, float]


def log_mean(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.log1p(frame[columns].clip(lower=0.0)).mean(axis=1).to_numpy()


def rmsle(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.log1p(pred) - np.log1p(actual)))))


def rmspe(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(pred / actual - 1.0))))


def load_reference(oof: Path) -> pd.DataFrame:
    keys = ["fold", "HubID", "Date"]
    merged: pd.DataFrame | None = None
    for seed in HP17_SEEDS:
        part = pd.read_csv(oof / f"hp17_fix1000_f1-4_s{seed}.csv.gz")
        if merged is None:
            merged = part[[*keys, "IsOpen", "ActualOrderVolume"]]
        merged = merged.merge(part[[*keys, "pred"]].rename(columns={"pred": f"hp17_{seed}"}), on=keys, how="left",
                              validate="one_to_one")
    tabpfn = pd.read_csv(oof / "tabpfn_mix_f1-4_server.csv.gz")[[*keys, "pred"]].rename(columns={"pred": "tabpfn"})
    merged = merged.merge(tabpfn, on=keys, how="left", validate="one_to_one")
    merged = merged[merged["fold"].isin(FOLDS)].reset_index(drop=True)
    if merged.isna().any().any() or not merged.groupby("fold").size().eq(ROWS_PER_FOLD).all():
        raise ValueError("the frozen out-of-fold files are incomplete")
    logs = ((1.0 - TABPFN_WEIGHT) * log_mean(merged, [f"hp17_{s}" for s in HP17_SEEDS])
            + TABPFN_WEIGHT * log_mean(merged, ["tabpfn"]))
    reference = np.where(merged["IsOpen"].eq(1), np.expm1(logs), 0.0)
    frame = merged.rename(columns={"HubID": "Store", "ActualOrderVolume": "Actual"})
    frame = frame.assign(Date=frame["Date"].str.slice(0, 10), Reference=reference)
    return frame[["fold", *KEYS, "IsOpen", "Actual", "Reference"]]


def check_reference(frame: pd.DataFrame) -> None:
    for fold, expected in EXPECTED_REFERENCE.items():
        part = frame[frame["fold"] == fold]
        found = rmsle(part["Actual"].to_numpy(), part["Reference"].to_numpy())
        if abs(found - expected) > 1e-6:
            raise ValueError(f"fold {fold}: frozen blend scores {found:.6f}, expected {expected:.6f}")


def add_members(frame: pd.DataFrame, folder: Path, arm: str) -> pd.DataFrame:
    """Add each model's forecasts; they must cover exactly the open rows. Closed rows become 0."""
    for kind in ("lgb", "net"):
        for member in MEMBERS:
            name = f"{arm}_{kind}_{member}"
            parts = [pd.read_csv(folder / arm / f"fold{fold}_{kind}_{member}.csv.gz").assign(fold=fold)
                     for fold in FOLDS]
            table = pd.concat(parts, ignore_index=True).rename(columns={"Prediction": name})
            table = table.assign(Date=table["Date"].astype(str).str.slice(0, 10))
            merged = frame.merge(table, on=["fold", *KEYS], how="left", validate="one_to_one")
            is_open = merged["IsOpen"].eq(1)
            if len(table) != int(is_open.sum()) or not merged[name].notna().equals(is_open):
                raise ValueError(f"{name}: forecasts do not cover exactly the open rows")
            frame = merged.assign(**{name: merged[name].fillna(0.0)})
    return frame


def blend(frame: pd.DataFrame, arm: str, trees: tuple[int, ...], nets: tuple[int, ...], weight: float) -> np.ndarray:
    tree_logs = log_mean(frame, [f"{arm}_lgb_{m}" for m in trees])
    net_logs = log_mean(frame, [f"{arm}_net_{m}" for m in nets])
    return np.where(frame["IsOpen"].eq(1), np.expm1((1.0 - weight) * tree_logs + weight * net_logs), 0.0)


def fold_scores(frame: pd.DataFrame, pred: np.ndarray, positive_only: bool = False, percent: bool = False) -> Scores:
    metric = rmspe if percent else rmsle
    result = {}
    for fold in FOLDS:
        mask = frame["fold"].eq(fold).to_numpy()
        if positive_only or percent:
            mask = mask & frame["Actual"].gt(0).to_numpy()
        result[fold] = metric(frame["Actual"].to_numpy(float)[mask], pred[mask])
    return result


def subtract(reference: Scores, candidate: Scores) -> Scores:
    return {fold: reference[fold] - candidate[fold] for fold in FOLDS}


def mean(values: Scores) -> float:
    return float(np.mean([values[fold] for fold in FOLDS]))


def make_checks(gains: Scores, positive_gains: Scores, pair_gains: list[float]) -> dict[str, bool]:
    return {
        "mean_gain_at_least_0.0020": mean(gains) >= GATE,
        "two_folds_including_fold_4": sum(g > 0 for g in gains.values()) >= MIN_FOLDS and gains[LATEST_FOLD] > 0,
        "positive_sales_gain": mean(positive_gains) > 0,
        "every_pair_gains": len(pair_gains) == len(PAIRS) and all(g > 0 for g in pair_gains),
    }


def judge(frame: pd.DataFrame, arm: str) -> dict[str, object]:
    reference = frame["Reference"].to_numpy(float)
    candidate = blend(frame, arm, MEMBERS, MEMBERS, NET_WEIGHT)
    base = fold_scores(frame, reference)
    gains = subtract(base, fold_scores(frame, candidate))
    positive = subtract(fold_scores(frame, reference, True), fold_scores(frame, candidate, True))
    pairs = [mean(subtract(base, fold_scores(frame, blend(frame, arm, trees, nets, NET_WEIGHT))))
             for trees, nets in PAIRS]
    checks = make_checks(gains, positive, pairs)
    diagnostics = {
        "lightgbm_alone_rmsle": fold_scores(frame, blend(frame, arm, MEMBERS, MEMBERS, 0.0)),
        "networks_alone_rmsle": fold_scores(frame, blend(frame, arm, MEMBERS, MEMBERS, 1.0)),
        "blend_rmspe_positive_sales": fold_scores(frame, candidate, percent=True),
        "reference_rmspe_positive_sales": fold_scores(frame, reference, percent=True),
    }
    result = {"rmsle": fold_scores(frame, candidate), "gains": gains, "mean_gain": mean(gains),
              "positive_sales_gains": positive, "pair_mean_gains": pairs, "checks": checks,
              "diagnostics_only": diagnostics}
    if arm == "R1":
        return {**result, "PASS": all(checks.values())}
    return {**result, "label": "HINDSIGHT: uses actual weather, so it can never pass"}


def compare_arms(r1: Scores, r2: Scores) -> dict[str, object]:
    gains = subtract(r1, r2)
    useful = mean(gains) >= HINDSIGHT_GATE and sum(g > 0 for g in gains.values()) >= MIN_FOLDS
    return {"r2_gain_over_r1": gains, "mean": mean(gains), "useful_in_hindsight": bool(useful)}


def summarise(oof: Path, predictions: Path) -> dict[str, object]:
    frame = load_reference(oof)
    check_reference(frame)
    reference = fold_scores(frame, frame["Reference"].to_numpy(float))
    for arm in ("R1", "R2"):
        frame = add_members(frame, predictions, arm)
    results = {arm: judge(frame, arm) for arm in ("R1", "R2")}
    return {"reference_rmsle": reference, "results": results,
            "state_and_weather": compare_arms(results["R1"]["rmsle"], results["R2"]["rmsle"])}


def self_test(oof: Path) -> None:
    good = {2: 0.0021, 3: 0.0021, 4: 0.0021}
    if not all(make_checks(good, good, [0.001] * 3).values()):
        raise AssertionError("a result that meets every rule was rejected")
    failing = {
        "mean_gain_at_least_0.0020": make_checks({f: 0.0019 for f in FOLDS}, good, [0.001] * 3),
        "two_folds_including_fold_4": make_checks({2: 0.01, 3: 0.01, 4: -0.0001}, good, [0.001] * 3),
        "positive_sales_gain": make_checks(good, {f: -0.0001 for f in FOLDS}, [0.001] * 3),
        "every_pair_gains": make_checks(good, good, [0.001, 0.001, -0.0001]),
    }
    if any(checks[name] for name, checks in failing.items()):
        raise AssertionError("a result that breaks a rule was accepted")
    if compare_arms({f: 0.1 for f in FOLDS}, {f: 0.0989 for f in FOLDS})["useful_in_hindsight"]:
        raise AssertionError("the hindsight rule is wrong")
    if not np.isclose(rmsle(np.array([0.0, np.e - 1]), np.array([0.0, 0.0])), np.sqrt(0.5)):
        raise AssertionError("RMSLE is wrong")
    check_reference(load_reference(oof))
    print("SCORING SELF TEST PASSED (the frozen blend was reproduced)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("self-test", "summarise"))
    parser.add_argument("--oof", type=Path, required=True, help="3_endsem/artifacts/oof")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step == "self-test":
        self_test(args.oof)
        return
    if args.predictions is None or args.out is None:
        parser.error("summarise needs --predictions and --out")
    summary = summarise(args.oof, args.predictions)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

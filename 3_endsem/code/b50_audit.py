"""Recompute the B50 development-fold scores from the saved forecasts, without fitting a model.

Input:  artifacts/oof/b50_f1-5.csv.gz (audited blend, R1 and the actual volumes on folds 1-5). The audited column is also
        checked against the hp17 and TabPFN-TS files in artifacts/oof.
Output: results/b50_fold_scores.csv and results/b50_checks.json

These are development scores, and B50 is exploratory research, not the submitted model (status change 6-9 Dec 2026). Sales from
these folds and from the forecast window helped choose R1's design, so the gains are not independently validated
(docs/B50_PROVENANCE.md). The `audited` column is the final model's as-frozen score (docs/METHODOLOGY_FIXES.md).

usage (from the 3_endsem folder):  python code/b50_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OOF, RES = ROOT / "artifacts" / "oof", ROOT / "results"
RAW = ROOT.parent / "1_midterm" / "data" / "raw" / "orders_train.csv"
SEEDS = (20260807, 20260808, 20260809)
FOLDS = (1, 2, 3, 4, 5)
KEYS = ["fold", "HubID", "Date"]
SPECIAL = (("2015-02-12", "2015-02-18"), ("2015-03-29", "2015-04-12"))  # Carnival, and the period around Easter
HOLIDAY_DAYS = 3


def rmsle(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.log1p(pred) - np.log1p(actual)))))


def audited_blend() -> pd.DataFrame:
    """0.8 x mean log1p of three hp17 seeds + 0.2 x log1p of TabPFN-TS (the 365/730 log mix); closed rows 0."""
    parts = []
    for tag, tabs in (("f1-4", ["tabpfn_mix_f1-4_server"]), ("f5", ["tabpfn365_f5", "tabpfn730_f5"])):
        frame = pd.read_csv(OOF / f"{tabs[0]}.csv.gz")[[*KEYS, "IsOpen"]]
        names = [f"hp17_fix1000_{tag}_s{s}" for s in SEEDS] + tabs
        for name in names:
            part = pd.read_csv(OOF / f"{name}.csv.gz")[[*KEYS, "pred"]].rename(columns={"pred": name})
            frame = frame.merge(part, on=KEYS, how="left", validate="one_to_one")
        logs = np.log1p(frame[names].clip(lower=0.0))
        mixed = 0.8 * logs[names[:3]].mean(axis=1) + 0.2 * logs[names[3:]].mean(axis=1)
        parts.append(frame[KEYS].assign(check=np.where(frame["IsOpen"].eq(1), np.expm1(mixed), 0.0)))
    return pd.concat(parts, ignore_index=True)


def load() -> pd.DataFrame:
    frame = pd.read_csv(OOF / "b50_f1-5.csv.gz")
    joined = frame.merge(audited_blend(), on=KEYS, how="left", validate="one_to_one")
    if joined["check"].isna().any() or np.abs(np.log1p(joined["check"]) - np.log1p(joined["audited"])).max() > 1e-6:
        raise ValueError("the audited column does not match the saved hp17 and TabPFN-TS forecasts")
    mixed = np.expm1(0.5 * np.log1p(joined["audited"]) + 0.5 * np.log1p(joined["r1"]))
    return joined.drop(columns="check").assign(b50=mixed)


def day_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    raw = pd.read_csv(RAW, usecols=["Date", "RegionalHoliday"])
    dates = pd.to_datetime(frame["Date"])
    special = np.zeros(len(frame), dtype=bool)
    for start, end in SPECIAL:
        special |= dates.between(start, end).to_numpy()
    for day in pd.to_datetime(raw.loc[raw["RegionalHoliday"] != 0, "Date"].unique()):
        special |= (dates - day).dt.days.abs().le(HOLIDAY_DAYS).to_numpy()
    selling = (frame["IsOpen"].eq(1) & frame["actual"].gt(0)).to_numpy()
    return {"all_rows": np.ones(len(frame), dtype=bool), "days_with_sales": selling,
            "ordinary_days": selling & ~special}


def score_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rows_name, mask in day_masks(frame).items():
        for fold in FOLDS:
            part = frame[mask & frame["fold"].eq(fold).to_numpy()]
            values = {m: rmsle(part["actual"].to_numpy(), part[m].to_numpy()) for m in ("audited", "r1", "b50")}
            rows.append({"rows": rows_name, "fold": fold, "n": len(part), **values})
    return pd.DataFrame(rows).round(6)


def checks(table: pd.DataFrame) -> dict[str, dict[str, object]]:
    """The four conditions fixed before R1 was scored on folds 1 and 5 and before any B50 score."""
    result = {}
    for model in ("r1", "b50"):
        gains = {name: dict(zip(part["fold"], part["audited"] - part[model])) for name, part in table.groupby("rows")}
        ordinary = [gains["ordinary_days"][k] for k in FOLDS]
        passed = {
            "fold5_summer": gains["days_with_sales"][5] >= 0.0012 and gains["all_rows"][5] > 0,
            "ordinary_days": float(np.mean(ordinary)) > 0 and sum(g > 0 for g in ordinary) >= 3,
            "fold1_not_much_worse": gains["all_rows"][1] >= -0.0020,
            "folds_2_4_mean_gain": float(np.mean([gains["all_rows"][k] for k in (2, 3, 4)])) >= 0.0020}
        result[model] = {**{k: bool(v) for k, v in passed.items()},
                         "ordinary_mean_gain": round(float(np.mean(ordinary)), 5),
                         "ordinary_folds_improved": sum(g > 0 for g in ordinary),
                         "mean_rmsle_folds_1_4": round(float(table.query("rows == 'all_rows' and fold <= 4")[model]
                                                             .mean()), 5),
                         "PASS": all(bool(v) for v in passed.values())}
    return result


def main() -> None:
    table = score_table(load())
    table.to_csv(RES / "b50_fold_scores.csv", index=False)
    result = checks(table)
    (RES / "b50_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

"""Rescore the audited arm and B50 under the production training protocol (see PLAN.md).

audited_prod = expm1(0.8 * mean_seeds log1p(hp17 production dry-run) + 0.2 * log1p(TabPFN-TS mix)); closed = 0
b50_prod     = expm1(0.5 * log1p(audited_prod) + 0.5 * log1p(R1))
Purged (reported) audited and R1 come from artifacts/oof/b50_f1-5.csv.gz. Day masks reuse code/b50_audit.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = Path.home() / "kush_work/improve_2026-12-04/ShadowDsc10-ShadowHub/3_endsem"
sys.path.insert(0, str(REPO / "code"))
import b50_audit as ba  # noqa: E402

SEEDS = (20260807, 20260808, 20260809)


def rmsle(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.log1p(p) - np.log1p(a)))))


def tabpfn_mix() -> pd.DataFrame:
    """TabPFN-TS 365/730 log mix per row, exactly as b50_audit.audited_blend uses it."""
    a = pd.read_csv(ba.OOF / "tabpfn_mix_f1-4_server.csv.gz", parse_dates=["Date"])[["fold", "HubID", "Date", "pred"]]
    f5 = [pd.read_csv(ba.OOF / f"{n}.csv.gz", parse_dates=["Date"]).set_index(["fold", "HubID", "Date"])["pred"]
          for n in ("tabpfn365_f5", "tabpfn730_f5")]
    mix5 = np.expm1(0.5 * np.log1p(f5[0].clip(lower=0)) + 0.5 * np.log1p(f5[1].clip(lower=0))).rename("pred").reset_index()
    return pd.concat([a, mix5]).rename(columns={"pred": "tabpfn"})


def production_seeds() -> pd.DataFrame:
    parts = []
    for fold in range(1, 6):
        pred = pd.read_csv(HERE / f"fold{fold}/dry_run_fold{fold}_predictions.csv", parse_dates=["Date"])
        frame = pred[["HubID", "Date", "IsOpen"]].assign(fold=fold)
        for seed in SEEDS:
            frame[f"s{seed}"] = np.load(HERE / f"fold{fold}/test_pred_lightgbm_s{seed}.npy")
        parts.append(frame)
    return pd.concat(parts)


def build() -> pd.DataFrame:
    base = pd.read_csv(ba.OOF / "b50_f1-5.csv.gz", parse_dates=["Date"])
    prod = production_seeds().merge(tabpfn_mix(), on=["fold", "HubID", "Date"], how="left")
    df = base.merge(prod.drop(columns="IsOpen"), on=["fold", "HubID", "Date"], how="left", validate="one_to_one")
    assert df[[f"s{s}" for s in SEEDS] + ["tabpfn"]].notna().all().all(), "missing production or TabPFN rows"
    trees = np.log1p(df[[f"s{s}" for s in SEEDS]].clip(lower=0)).mean(axis=1)
    open_ = df["IsOpen"].eq(1)
    df["audited_prod"] = np.where(open_, np.expm1(0.8 * trees + 0.2 * np.log1p(df["tabpfn"].clip(lower=0))), 0.0)
    df["hp17_prod"] = np.where(open_, np.expm1(trees), 0.0)
    df["b50_prod"] = np.where(open_, np.expm1(0.5 * np.log1p(df["audited_prod"]) + 0.5 * np.log1p(df["r1"])), 0.0)
    df["b50"] = np.where(open_, np.expm1(0.5 * np.log1p(df["audited"]) + 0.5 * np.log1p(df["r1"])), 0.0)
    return df


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    masks = ba.day_masks(df)
    masks["excl_open_zero"] = ~(df["IsOpen"].eq(1) & df["actual"].eq(0)).to_numpy()
    models = ("audited", "audited_prod", "hp17_prod", "r1", "b50", "b50_prod")
    for name, mask in masks.items():
        for fold in range(1, 6):
            part = df[mask & df["fold"].eq(fold).to_numpy()]
            rows.append({"rows": name, "fold": fold, "n": len(part),
                         **{m: rmsle(part["actual"].to_numpy(), part[m].to_numpy()) for m in models}})
    t = pd.DataFrame(rows)
    t["b50_gain_reported"] = t["audited"] - t["b50"]
    t["b50_gain_prod"] = t["audited_prod"] - t["b50_prod"]
    return t


def main() -> None:
    df = build()
    t = table(df)
    t.round(5).to_csv(HERE / "prodprotocol_fold_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    m = t[t.fold.le(4)].groupby("rows")[["audited", "audited_prod", "r1", "b50", "b50_prod"]].mean()
    m["gain_reported_%"] = 100 * (m["audited"] - m["b50"]) / m["audited"]
    m["gain_prod_%"] = 100 * (m["audited_prod"] - m["b50_prod"]) / m["audited_prod"]
    print("\nMean over folds 1-4\n" + m.round(4).to_string())
    m.round(5).to_csv(HERE / "prodprotocol_mean_f1-4.csv")


if __name__ == "__main__":
    main()

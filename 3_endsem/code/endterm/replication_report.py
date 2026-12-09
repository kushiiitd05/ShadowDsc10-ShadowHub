"""Pre-registered replication criteria for Track A, and the tables and figures of the replication run.

    python replication_report.py criteria <results.csv>                         # print PASS/FAIL per criterion
    python replication_report.py all <run_dir> <results_out_dir> <figures_dir>  # criteria, comparison, speed-up, slopes, figures

The criteria are fixed in docs/TRACKA_REPLICATION_PREREG.md and committed before the replication is scored. They are checked on the
main run's results too (test_replication_split.py): each one is a headline claim of the report, so each must hold on fold 4.
Every statistic is a median over the repetitions at one size, as in the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from make_plots import band, full_value, slope, speedup_table  # noqa: E402

MAIN_RESULTS = HERE.parents[1] / "results" / "endterm_run1_results.csv"
SIZES = [2_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]
MID_SIZES = [5_000, 10_000, 25_000, 50_000, 100_000]   # "every mid size" of the abstract and the Plot 1 caption
COL_SIZES = [10, 20, 40, 80, 160]

# Pre-registered tolerances (docs/TRACKA_REPLICATION_PREREG.md, section 5)
TOL_TWO_K_LOSS = 0.002        # at 2k the coreset "ties or loses": it must not beat uniform by more than this
TOL_HUB_STRAT = 0.001         # hub-stratified "no better than uniform": mean gap over the sizes must not be below -0.001
TOL_CORESET_VS_FULL = 0.10    # coreset at 50k within 10% (relative) of the full model (fold 4: 4.7%)
TOL_TREE_OVER_RIDGE = 0.20    # LightGBM at least 20% lower RMSLE than ridge (fold 4: 35.8%)
TOL_RIDGE_FLAT = 0.005        # ridge: every method within 0.005 of the full model from 5k rows (report: 0.003)
TOL_COLS_160, TOL_COLS_40 = 0.07, 0.15   # importance columns within 7% / 15% of the full model at k = 160 / 40 (fold 4: 3.5% / 7.8%)
RIDGE_RATIO_BAND = (0.25, 0.75)          # slope ratio Plot5/Plot3 of ridge's coreset: "close to the predicted 0.5" (fold 4: 0.66)
ALPHA_LGBM_MIN, ALPHA_RIDGE_MAX = 1.5, 1.1   # roughness of the rough models (fold 4: 2.45 and 1.01)
SPEEDUP_BAND = (1.0, 10.0)    # coreset speed-up at 50k: same order of magnitude as the reported 2.75x


@dataclass
class Criterion:
    cid: str
    headline: bool
    claim: str   # the report's claim, in short
    rule: str    # the checkable rule
    check: Callable[["Results"], tuple[str, bool]]


class Results:
    """Medians over repetitions of one results.csv."""

    def __init__(self, data: pd.DataFrame) -> None:
        self.data = data
        self.speed = speedup_table(data)

    def med(self, model: str, method: str, m: int, column: str) -> float:
        sub = self.data[(self.data.model == model) & (self.data.method == method) & (self.data.m == m)]
        return float(sub[column].median())

    def full(self, model: str, column: str = "test_rmsle") -> float:
        return full_value(self.data, model, column)

    def speedup(self, model: str, method: str, m: int) -> float:
        row = self.speed[(self.speed.model == model) & (self.speed.method == method) & (self.speed.m == m)]
        return float(row["speedup"].iloc[0])

    def slope(self, model: str, method: str, column: str) -> float:
        return slope(self.data, model, method, column)

    def ratio(self, model: str) -> float:
        col5 = "test_pred_l2" if model == "lgbm" else "param_l2"
        return self.slope(model, "sensitivity", col5) / self.slope(model, "sensitivity", "train_gap")


def _fmt(values) -> str:
    return ", ".join(f"{v:.4f}" for v in values)


def _wins(r: Results, model: str, col: str, sizes: list[int]) -> tuple[list[float], list[float]]:
    return [r.med(model, "sensitivity", m, col) for m in sizes], [r.med(model, "uniform", m, col) for m in sizes]


def a1(r: Results) -> tuple[str, bool]:
    c, u = r.med("lgbm", "sensitivity", 50_000, "test_rmsle"), r.med("lgbm", "uniform", 50_000, "test_rmsle")
    return f"coreset {c:.4f} vs uniform {u:.4f} (diff {c - u:+.4f})", c < u


def a2(r: Results) -> tuple[str, bool]:
    c, u = _wins(r, "lgbm", "test_rmsle", MID_SIZES)
    diffs = np.array(c) - np.array(u)
    return "coreset-uniform at 5k,10k,25k,50k,100k: " + _fmt(diffs), bool((diffs < 0).all())


def a3(r: Results) -> tuple[str, bool]:
    c, u = r.med("lgbm", "sensitivity", 200_000, "test_rmsle"), r.med("lgbm", "uniform", 200_000, "test_rmsle")
    return f"coreset {c:.4f} vs uniform {u:.4f} (diff {c - u:+.4f})", c < u


def a4(r: Results) -> tuple[str, bool]:
    d = r.med("lgbm", "sensitivity", 2_000, "test_rmsle") - r.med("lgbm", "uniform", 2_000, "test_rmsle")
    return f"coreset-uniform at 2k {d:+.4f}", d >= -TOL_TWO_K_LOSS


def a5(r: Results) -> tuple[str, bool]:
    h = np.array([r.med("lgbm", "hub_stratified", m, "test_rmsle") for m in SIZES])
    u = np.array([r.med("lgbm", "uniform", m, "test_rmsle") for m in SIZES])
    mean = float((h - u).mean())
    return f"mean over 7 sizes of hub-stratified-uniform {mean:+.4f}", mean >= -TOL_HUB_STRAT


def a6(r: Results) -> tuple[str, bool]:
    c, f = r.med("lgbm", "sensitivity", 50_000, "test_rmsle"), r.full("lgbm")
    rel = (c - f) / f
    return f"coreset 50k {c:.4f}, full {f:.4f}, gap {c - f:+.4f} = {100 * rel:.1f}%", rel <= TOL_CORESET_VS_FULL


def a7(r: Results) -> tuple[str, bool]:
    c, u = r.med("lgbm", "sensitivity", 50_000, "test_rmsle"), r.med("lgbm", "uniform", 100_000, "test_rmsle")
    return f"coreset 50k {c:.4f} vs uniform 100k {u:.4f}", u >= c


def a8(r: Results) -> tuple[str, bool]:
    t, g = r.full("lgbm"), r.full("ridge")
    return f"LightGBM {t:.4f} vs ridge {g:.4f}: {100 * (1 - t / g):.1f}% lower", t <= (1 - TOL_TREE_OVER_RIDGE) * g


def b1(r: Results) -> tuple[str, bool]:
    f = r.full("ridge")
    worst = max(abs(r.med("ridge", meth, m, "test_rmsle") - f) for meth in ("uniform", "hub_stratified", "sensitivity") for m in SIZES if m >= 5_000)
    return f"largest |median - full ridge {f:.4f}| over 3 methods x sizes >= 5k: {worst:.4f}", worst <= TOL_RIDGE_FLAT


def b2(r: Results) -> tuple[str, bool]:
    t_full = r.full("ridge", "t_train")
    totals = [r.med("ridge", "sensitivity", m, "t_build") + r.med("ridge", "sensitivity", m, "t_train") for m in SIZES]
    return f"ridge full fit {t_full:.2f} s; coreset build+train {min(totals):.2f}-{max(totals):.2f} s", min(totals) > t_full


def c1(r: Results) -> tuple[str, bool]:
    imp = [r.med("lgbm_cols", "importance", k, "test_rmsle") for k in COL_SIZES]
    uni = [r.med("lgbm_cols", "uniform", k, "test_rmsle") for k in COL_SIZES]
    return "importance vs random at k=10,20,40,80,160: " + ", ".join(f"{a:.4f}/{b:.4f}" for a, b in zip(imp, uni)), all(a < b for a, b in zip(imp, uni))


def c2(r: Results) -> tuple[str, bool]:
    f = r.full("lgbm")
    r160, r40 = (r.med("lgbm_cols", "importance", k, "test_rmsle") / f - 1 for k in (160, 40))
    return f"importance columns above full ({f:.4f}): k=160 {100 * r160:.1f}%, k=40 {100 * r40:.1f}%", r160 <= TOL_COLS_160 and r40 <= TOL_COLS_40


def d1(r: Results) -> tuple[str, bool]:
    s = r.data[r.data.method == "sensitivity"].groupby("model")["S"].agg(["min", "max"])
    ok = bool(((s["min"] >= 2.0) & (s["max"] <= 6.0)).all()) and set(s.index) == {"lgbm", "ridge"}
    return "S min-max over all repetitions and sizes: " + "; ".join(f"{k} {v['min']:.3f}-{v['max']:.3f}" for k, v in s.iterrows()), ok


def d2(r: Results) -> tuple[str, bool]:
    al = r.data[r.data.method == "sensitivity"].groupby("model")["alpha_max"].median()
    return f"median alpha_max: lgbm {al['lgbm']:.3f}, ridge {al['ridge']:.3f}", al["lgbm"] >= ALPHA_LGBM_MIN and al["ridge"] <= ALPHA_RIDGE_MAX


def e1(r: Results) -> tuple[str, bool]:
    c, u = _wins(r, "lgbm", "train_gap", SIZES)
    return "LightGBM train gap, coreset/uniform at 2k..200k: " + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(c, u)), all(a < b for a, b in zip(c, u))


def e2(r: Results) -> tuple[str, bool]:
    c, u = _wins(r, "lgbm", "test_pred_l2", SIZES)
    return "LightGBM prediction distance, coreset/uniform at 2k..200k: " + ", ".join(f"{a:.4f}/{b:.4f}" for a, b in zip(c, u)), all(a < b for a, b in zip(c, u))


def e3(r: Results) -> tuple[str, bool]:
    s = {(mo, me, col): r.slope(mo, me, col) for mo, col5 in (("lgbm", "test_pred_l2"), ("ridge", "param_l2")) for me in ("sensitivity", "uniform") for col in ("train_gap", col5)}
    return "slopes: " + "; ".join(f"{mo} {me} {col} {v:+.2f}" for (mo, me, col), v in s.items()), all(v < 0 for v in s.values())


def e4(r: Results) -> tuple[str, bool]:
    c, u = r.slope("lgbm", "sensitivity", "train_gap"), r.slope("lgbm", "uniform", "train_gap")
    return f"LightGBM Plot 3 slope coreset {c:+.2f}, uniform {u:+.2f}", c < u


def e5(r: Results) -> tuple[str, bool]:
    q = r.ratio("ridge")
    return f"ridge Plot5/Plot3 slope ratio (coreset) {q:.2f}", RIDGE_RATIO_BAND[0] <= q <= RIDGE_RATIO_BAND[1]


def e6(r: Results) -> tuple[str, bool]:
    a, b = r.ratio("lgbm"), r.ratio("ridge")
    return f"slope ratio Plot5/Plot3 (coreset): LightGBM {a:.2f}, ridge {b:.2f}", a < b


def e7(r: Results) -> tuple[str, bool]:
    c, u = r.med("ridge", "sensitivity", 2_000, "train_gap"), r.med("ridge", "uniform", 2_000, "train_gap")
    return f"ridge train gap at 2k: coreset {c:.4f} vs uniform {u:.4f}", c < u


def f1(r: Results) -> tuple[str, bool]:
    s = r.speedup("lgbm", "sensitivity", 50_000)
    return f"LightGBM coreset speed-up at 50k incl. build {s:.2f}x (full fit {r.full('lgbm', 't_train'):.1f} s)", SPEEDUP_BAND[0] < s < SPEEDUP_BAND[1]


def f2(r: Results) -> tuple[str, bool]:
    pairs = [(r.speedup("lgbm", "uniform", m), r.speedup("lgbm", "sensitivity", m)) for m in SIZES[:-1]]
    return "uniform/coreset speed-up at 2k..100k: " + ", ".join(f"{a:.2f}/{b:.2f}" for a, b in pairs), all(a > b for a, b in pairs)


def f3(r: Results) -> tuple[str, bool]:
    s = [r.speedup("lgbm", "sensitivity", m) for m in SIZES[2:]]
    return "LightGBM coreset speed-up at 10k..200k: " + ", ".join(f"{v:.2f}" for v in s), all(v > 1.0 for v in s)


CRITERIA: list[Criterion] = [
    Criterion("A1", True, "the 50k coreset beats uniform sampling (abstract, Plot 1 table: -0.0032)", "LightGBM median test RMSLE, coreset < uniform at m = 50k", a1),
    Criterion("A2", True, "the coreset beats uniform at every mid size (abstract; Plot 1 caption: 5k-100k)", "coreset < uniform at all of 5k, 10k, 25k, 50k, 100k", a2),
    Criterion("A3", False, "the coreset wins from 5k to 200k rows (Reading paragraph)", "coreset < uniform at m = 200k", a3),
    Criterion("A4", False, "at 2k the coreset ties or loses", f"coreset - uniform at 2k >= -{TOL_TWO_K_LOSS}", a4),
    Criterion("A5", False, "hub-stratified sampling is no better than uniform", f"mean over the 7 sizes of (hub-stratified - uniform) >= -{TOL_HUB_STRAT}", a5),
    Criterion("A6", True, "a 50k coreset (4.4% of the rows) is close to the full model (abstract: within 0.0048)", f"(coreset 50k - full) / full <= {TOL_CORESET_VS_FULL}", a6),
    Criterion("A7", False, "to match the 50k coreset, uniform needs 100k-200k rows", "uniform at 100k >= coreset at 50k", a7),
    Criterion("A8", False, "the tree model is 36% lower in RMSLE than ridge", f"full LightGBM RMSLE <= {1 - TOL_TREE_OVER_RIDGE:.1f} x full ridge RMSLE", a8),
    Criterion("B1", False, "ridge: all methods lie within 0.003 of the full model from 5k rows, sampling barely matters", f"max |median - full ridge| over methods and sizes >= 5k <= {TOL_RIDGE_FLAT}", b1),
    Criterion("B2", False, "ridge: the build costs more than the full fit, so sampling saves nothing", "ridge coreset build + train > full ridge fit time at every size", b2),
    Criterion("C1", True, "importance-chosen columns beat random columns", "importance < random in median test RMSLE at every k in {10, 20, 40, 80, 160}", c1),
    Criterion("C2", False, "fewer than half of the columns carry almost all of the signal (k=160: 0.1058, k=40: 0.1102)", f"importance columns within {TOL_COLS_160:.0%} (k=160) and {TOL_COLS_40:.0%} (k=40) of the full model", c2),
    Criterion("D1", True, "S lies in [2, 6] for both models", "every repetition and size: 2 <= S <= 6 (also enforced by test_coreset.py)", d1),
    Criterion("D2", False, "rough LightGBM models are rough (alpha_max 2.45), a 20k-row ridge is almost optimal (1.01)", f"median alpha_max: LightGBM >= {ALPHA_LGBM_MIN}, ridge <= {ALPHA_RIDGE_MAX}", d2),
    Criterion("E1", False, "Plot 3 (LightGBM): the coreset's training-loss gap is lower at every size", "coreset < uniform at all 7 sizes", e1),
    Criterion("E2", False, "Plot 5 (LightGBM): the coreset's test predictions are closer to x* at every size", "coreset < uniform at all 7 sizes", e2),
    Criterion("E3", True, "gaps and model differences fall with m: all log-log slopes of Plots 3 and 5 are negative", "8 slopes (2 models x 2 methods x Plots 3, 5) all < 0", e3),
    Criterion("E4", False, "Plot 3 (LightGBM): the coreset closes the gap faster (slope -0.59 vs -0.48)", "coreset slope < uniform slope", e4),
    Criterion("E5", False, "ridge: parameter error falls at about half the rate of the loss gap (ratio 0.66 vs 0.5)", f"ridge coreset slope ratio Plot5/Plot3 in [{RIDGE_RATIO_BAND[0]}, {RIDGE_RATIO_BAND[1]}]", e5),
    Criterion("E6", False, "for trees the slope ratio is smaller than for ridge (0.33 vs 0.66)", "LightGBM ratio < ridge ratio", e6),
    Criterion("E7", False, "ridge: the coreset helps the training gap at small sizes (0.030 vs 0.084 at 2k)", "ridge train gap, coreset < uniform at 2k", e7),
    Criterion("F1", True, "the 50k coreset is 2.75x faster than the full fit including its build", f"LightGBM coreset speed-up at 50k in ({SPEEDUP_BAND[0]}, {SPEEDUP_BAND[1]})", f1),
    Criterion("F2", False, "uniform is always faster than the coreset (no build)", "LightGBM uniform speed-up > coreset speed-up at 2k-100k", f2),
    Criterion("F3", False, "the coreset is faster than the full fit from 10k to 200k (3.25x ... 1.85x)", "LightGBM coreset speed-up > 1 at 10k, 25k, 50k, 100k, 200k", f3),
]


def evaluate(data: pd.DataFrame) -> pd.DataFrame:
    r = Results(data)
    rows = []
    for c in CRITERIA:
        observed, passed = c.check(r)
        rows.append({"id": c.cid, "headline": c.headline, "claim": c.claim, "rule": c.rule, "observed": observed, "result": "PASS" if passed else "FAIL"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables


def comparison(main: pd.DataFrame, rep: pd.DataFrame) -> pd.DataFrame:
    """Main run (fold 4) and replication side by side: one row per (section, model, method, m, metric)."""
    rows: list[dict] = []

    def add(section: str, model: str, method: str, m, metric: str, a: float, b: float) -> None:
        rows.append({"section": section, "model": model, "method": method, "m": m, "metric": metric, "fold4_main": a, "replication": b, "difference": b - a})

    def meds(data: pd.DataFrame) -> pd.DataFrame:
        sub = data[~data.method.eq("full")]
        return sub.groupby(["model", "method", "m"]).median(numeric_only=True)

    ma, mb = meds(main), meds(rep)
    for (model, method, m) in ma.index:
        if (model, method, m) not in mb.index:
            continue
        cols = ["test_rmsle"] if model == "lgbm_cols" else ["test_rmsle", "test_rmsle_excl_open0", "train_gap", "test_gap", "test_pred_l2" if model == "lgbm" else "param_l2", "t_build", "t_train"]
        for col in cols:
            if col in ma.columns and pd.notna(ma.loc[(model, method, m), col]) and pd.notna(mb.loc[(model, method, m), col]):
                add("sizes" if model != "lgbm_cols" else "columns", model, method, int(m), col, float(ma.loc[(model, method, m), col]), float(mb.loc[(model, method, m), col]))
    sa, sb = speedup_table(main).set_index(["model", "method", "m"]), speedup_table(rep).set_index(["model", "method", "m"])
    for key in sa.index:
        if key in sb.index:
            add("speedup", key[0], key[1], int(key[2]), "speedup", float(sa.loc[key, "speedup"]), float(sb.loc[key, "speedup"]))
            add("speedup", key[0], key[1], int(key[2]), "delta_vs_full", float(sa.loc[key, "delta_vs_full"]), float(sb.loc[key, "delta_vs_full"]))
    for model in ("lgbm", "ridge"):
        for col in ("test_rmsle", "test_rmsle_excl_open0", "test_r2", "t_train", "opt", "test_loss_mean"):
            add("full model", model, "full", "", col, full_value(main, model, col), full_value(rep, model, col))
        add("full model", model, "full", "", "training rows P", float(main[(main.model == model) & (main.method == "full")]["m"].iloc[0]), float(rep[(rep.model == model) & (rep.method == "full")]["m"].iloc[0]))
        col5 = "test_pred_l2" if model == "lgbm" else "param_l2"
        for method in ("sensitivity", "uniform"):
            for col in ("train_gap", col5):
                add("slopes", model, method, "", f"slope {col}", slope(main, model, method, col), slope(rep, model, method, col))
        add("slopes", model, "sensitivity", "", "slope ratio Plot5/Plot3", Results(main).ratio(model), Results(rep).ratio(model))
    for model in ("lgbm", "ridge"):
        for col in ("S", "alpha_max"):
            a = main[(main.model == model) & (main.method == "sensitivity")][col].median()
            b = rep[(rep.model == model) & (rep.method == "sensitivity")][col].median()
            add("sensitivity", model, "sensitivity", "", f"median {col}", float(a), float(b))
    for model, method in (("lgbm", "sensitivity"), ("ridge", "sensitivity")):
        for m in SIZES:
            a = Results(main).med(model, method, m, "test_rmsle") - Results(main).med(model, "uniform", m, "test_rmsle")
            b = Results(rep).med(model, method, m, "test_rmsle") - Results(rep).med(model, "uniform", m, "test_rmsle")
            add("coreset minus uniform", model, "sensitivity-uniform", m, "test_rmsle", float(a), float(b))
    return pd.DataFrame(rows)


def secondary_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Descriptive only (not a pass/fail criterion): per size, coreset vs uniform test RMSLE over the repetitions.

    `pair_win_rate` = share of all (coreset rep, uniform rep) pairs in which the coreset is lower; `p_perm` = exact one-sided
    permutation p-value for "mean coreset RMSLE < mean uniform RMSLE" (5 vs 5 repetitions: 252 splits). Not corrected for 7 sizes.
    """
    from itertools import combinations

    rows = []
    for model in ("lgbm", "ridge"):
        for m in SIZES:
            c = data[(data.model == model) & (data.method == "sensitivity") & (data.m == m)]["test_rmsle"].to_numpy()
            u = data[(data.model == model) & (data.method == "uniform") & (data.m == m)]["test_rmsle"].to_numpy()
            pooled, n_c = np.concatenate([c, u]), len(c)
            observed = c.mean() - u.mean()
            diffs = []
            for idx in combinations(range(len(pooled)), n_c):
                mask = np.zeros(len(pooled), bool)
                mask[list(idx)] = True
                diffs.append(pooled[mask].mean() - pooled[~mask].mean())
            rows.append({"model": model, "m": m, "n_coreset": len(c), "n_uniform": len(u), "median_diff": float(np.median(c) - np.median(u)), "mean_diff": float(observed),
                         "coreset_min": float(c.min()), "coreset_max": float(c.max()), "uniform_min": float(u.min()), "uniform_max": float(u.max()),
                         "bands_overlap": bool(c.min() <= u.max() and u.min() <= c.max()),
                         "pair_win_rate": float((c[:, None] < u[None, :]).mean()), "p_perm": float((np.array(diffs) <= observed + 1e-15).mean())})
    return pd.DataFrame(rows)


def slopes_text(data: pd.DataFrame) -> str:
    lines = []
    for model, col5 in (("lgbm", "test_pred_l2"), ("ridge", "param_l2")):
        s3, s5 = slope(data, model, "sensitivity", "train_gap"), slope(data, model, "sensitivity", col5)
        u3, u5 = slope(data, model, "uniform", "train_gap"), slope(data, model, "uniform", col5)
        lines.append(f"{model}: log-log slope of Plot 3 coreset {s3:.2f}, uniform {u3:.2f}; Plot 5 coreset {s5:.2f}, uniform {u5:.2f}; ratio Plot5/Plot3 (coreset) {s5 / s3:.2f}")
    lines.append(data[data.method == "sensitivity"].groupby("model")[["S", "alpha_max"]].median().to_string())
    return "\n".join(lines)


def sensitivity_summary(data: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    rows = []
    for model in ("lgbm", "ridge"):
        sub = data[(data.model == model) & (data.method == "sensitivity")].drop_duplicates("rep")
        row = {"model": model, "reps": len(sub), "S_min": sub["S"].min(), "S_median": sub["S"].median(), "S_max": sub["S"].max(),
               "alpha_max_min": sub["alpha_max"].min(), "alpha_max_median": sub["alpha_max"].median(), "alpha_max_max": sub["alpha_max"].max()}
        path = run_dir / f"sens_{model}_rep0.npy"
        if path.exists():
            p = np.load(path).astype(float)   # s_i / S
            share = p * len(p)               # multiples of the uniform share 1/n
            top = np.sort(p)[::-1][: max(1, len(p) // 100)].sum()
            row.update({"n_rows": len(p), "min_over_uniform_share": share.min(), "p50": np.quantile(share, 0.5), "p90": np.quantile(share, 0.9), "p99": np.quantile(share, 0.99),
                        "p999": np.quantile(share, 0.999), "max_over_uniform_share": share.max(), "mass_in_top_1pct_rows": top})
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures (style of code/make_figures.py)


def figures(data: pd.DataFrame, main: pd.DataFrame, run_dir: Path, fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_figures as mf  # sets the shared rcParams

    fig_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    note = "replication window, origin 2014-10-03"

    def save(fig, name: str) -> None:
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        made.extend([f"{name}.pdf", f"{name}.png"])

    models = (("lgbm", "LightGBM"), ("ridge", "Ridge"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, (model, title) in zip(axes, models):
        mf.curves(ax, data, model, "test_rmsle", ("uniform", "hub_stratified", "sensitivity"))
        full = full_value(data, model, "test_rmsle")
        ax.axhline(full, color=mf.INK, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[0] * 1.1, full, f" full data {full:.4f}", va="bottom", fontsize=6.5, color=mf.INK)
        ax.set_title(f"Plot 1 - {title}: test RMSLE vs summary size", fontsize=8, loc="left")
        ax.set_ylabel("test RMSLE (median, min-max band)")
    axes[0].legend(loc="upper right")
    fig.suptitle(note, fontsize=7, color=mf.GREY, y=1.02)
    save(fig, "trackA_rep_plot1")

    cols = data[data.model == "lgbm_cols"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for meth in ("uniform", "importance"):
        b = cols[cols.method == meth].groupby("m")["test_rmsle"].agg(["median", "min", "max"]).reset_index()
        st = mf.METHOD_STYLE[meth]
        ax.plot(b["m"], b["median"], color=st["color"], marker=st["marker"], ls=st["ls"], label="random columns" if meth == "uniform" else st["label"])
        ax.fill_between(b["m"], b["min"], b["max"], color=st["color"], alpha=0.12, lw=0)
    ax.set_xlabel("columns kept k (rows fixed at 200,000)")
    ax.set_ylabel("test RMSLE")
    ax.set_title("Columns: importance-chosen vs random", fontsize=8, loc="left")
    ax.legend()
    fig.suptitle(note, fontsize=7, color=mf.GREY, y=1.02)
    save(fig, "trackA_rep_plot1_columns")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, (model, title) in zip(axes, models):
        d = data[data.model == model].assign(total=lambda x: x["t_build"].fillna(0) + x["t_train"])
        mf.curves(ax, d, model, "total", ("uniform", "sensitivity"), logy=True)
        tfull = full_value(data, model, "t_train")
        ax.axhline(tfull, color=mf.INK, lw=0.8, ls=":")
        ax.text(2000, tfull, f" T_full {tfull:.1f} s", va="bottom", fontsize=6.5)
        ax.set_ylabel("T_build + T_train (s, log)")
        ax.set_title(f"Plot 2 - {title}: time (shared server, development)", fontsize=8, loc="left")
    axes[0].legend(loc="lower right")
    fig.suptitle(note, fontsize=7, color=mf.GREY, y=1.02)
    save(fig, "trackA_rep_plot2")

    specs = (("trackA_rep_plot3", "Plot 3", "train_gap", "F(P,y*)/opt - 1 (train)"), ("trackA_rep_plot4", "Plot 4", "test_gap", "|F(P_test,y*)/F(P,x*) - 1|"),
             ("trackA_rep_plot5", "Plot 5", None, "||y* - x*|| / ||x*||"))
    for name, label, col, what in specs:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
        for ax, (model, title) in zip(axes, models):
            column = col or ("test_pred_l2" if model == "lgbm" else "param_l2")
            mf.curves(ax, data, model, column, ("uniform", "sensitivity"), logy=True)
            ax.set_title(f"{label} - {title}: {what}" + (" (test predictions)" if col is None and model == "lgbm" else " (coefficients)" if col is None else ""), fontsize=7, loc="left")
        axes[0].legend(loc="upper right")
        fig.suptitle(note, fontsize=7, color=mf.GREY, y=1.02)
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, model in zip(axes, ("lgbm", "ridge")):
        path = run_dir / f"sens_{model}_rep0.npy"
        if not path.exists():
            continue
        s = np.load(path).astype(float)
        ax.hist(np.log10(s), bins=60, color=mf.ULTRA)
        ax.set_xlabel("log10(s_i / S)")
        ax.set_title(f"sensitivity scores ({model}), {note}", fontsize=8)
        ax.set_yscale("log")
    fig.tight_layout()
    save(fig, "trackA_rep_sensitivity_hist")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    ra, rb = Results(main), Results(data)
    for ax, (model, title) in zip(axes, models):
        a = [ra.med(model, "sensitivity", m, "test_rmsle") - ra.med(model, "uniform", m, "test_rmsle") for m in SIZES]
        b = [rb.med(model, "sensitivity", m, "test_rmsle") - rb.med(model, "uniform", m, "test_rmsle") for m in SIZES]
        ax.plot(SIZES, a, color=mf.GREY, marker="o", label="fold 4 (main run)")
        ax.plot(SIZES, b, color=mf.ULTRA, marker="D", label="replication window")
        ax.axhline(0, color=mf.INK, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("summary size m (rows, log scale)")
        ax.set_ylabel("coreset minus uniform, test RMSLE")
        ax.set_title(f"{title}: negative = coreset better", fontsize=8, loc="left")
    axes[0].legend(loc="upper right")
    save(fig, "trackA_rep_vs_fold4_coreset_minus_uniform")
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("criteria", "all"))
    ap.add_argument("path", type=Path, help="results.csv (criteria) or the run folder (all)")
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("fig_dir", type=Path, nargs="?")
    ap.add_argument("--main", type=Path, default=MAIN_RESULTS)
    args = ap.parse_args()
    if args.command == "criteria":
        print(evaluate(pd.read_csv(args.path)).drop(columns=["claim"]).to_string(index=False))
        return 0
    run_dir, out_dir, fig_dir = args.path, args.out_dir, args.fig_dir
    data, main_data = pd.read_csv(run_dir / "results.csv"), pd.read_csv(args.main)
    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_dir / "results.csv", index=False)
    for name in ("tuned.json", "run_meta.json"):
        if (run_dir / name).exists():
            (out_dir / name).write_text((run_dir / name).read_text())
    speedup_table(data).to_csv(out_dir / "speedup.csv", index=False)
    (out_dir / "slopes_and_S.txt").write_text(slopes_text(data) + "\n")
    sensitivity_summary(data, run_dir).to_csv(out_dir / "sensitivity_summary.csv", index=False)
    comparison(main_data, data).to_csv(out_dir / "comparison_vs_fold4.csv", index=False)
    secondary_stats(data).to_csv(out_dir / "secondary_stats_coreset_vs_uniform.csv", index=False)
    crit = evaluate(data)
    crit.to_csv(out_dir / "criteria_results.csv", index=False)
    print(crit.drop(columns=["claim"]).to_string(index=False))
    print(json.dumps(figures(data, main_data, run_dir, fig_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

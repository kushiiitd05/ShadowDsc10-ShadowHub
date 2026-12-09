"""End-term experiments: rows (uniform / hub-stratified / sensitivity coreset) and columns (importance / uniform), LightGBM and ridge.

Usage: python endterm_exp.py <proj_root> <out_dir> [--stage rows,cols] [--reps 5] [--n-jobs 16] [--sizes 2000,...]
                             [--fold 4] [--seed0 20261125] [--fold-dir DIR]
Fixed split: P = training origins whose label windows end before the test fold's origin (minus the tuning holdout), test = that fold.
Defaults (fold 4, seed 20261125, the project's folds folder) are the main run. The replication on a window no development decision
scored uses --fold 6 --seed0 20261209 --fold-dir <folder that holds fold_6_2014-10-03.csv.gz> (see replication.py).
Loss f_i = squared error on log1p(volume) over open rows with positive volume. Every fit uses the same settings and a fixed
number of rounds chosen once on the training-only holdout. Weights are normalised to mean 1. Results are appended to results.csv
(resume-safe: finished keys are skipped).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "improve"))
sys.path.insert(0, str(HERE.parent / "model"))
from coreset import (column_importance_subset, hub_stratified_indices, relative_gap, relative_l2, sample_coreset,  # noqa: E402
                     sensitivities, uniform_indices, weighted_ridge)
from replication import col_seed, rep_seed  # noqa: E402

SEED0 = 20261125   # main run; the replication passes --seed0
MAIN_FOLD = 4
SIZES = [2_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]
COL_SIZES = [10, 20, 40, 80, 160]
COL_ROWS = 200_000
LGB = dict(learning_rate=0.05, num_leaves=63, min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.2, reg_lambda=1.0)
ROUGH = dict(learning_rate=0.1, num_leaves=15, min_child_samples=20, colsample_bytree=0.5, n_estimators=60)


class Data:
    """Training matrix P (open, positive-volume rows), tuning holdout and the fixed test set."""

    def __init__(self, root: Path, n_jobs: int, fold: int = MAIN_FOLD, seed0: int = SEED0, fold_dir: Path | None = None) -> None:
        from exp_runner import prep, prepare_fold
        from src.model_pipeline import CATEGORICAL_COLUMNS

        ctx = prepare_fold(root, fold, seed0, fold_dir)
        self.n_jobs = n_jobs
        feats = [*ctx["columns"], "HubID_TE"]
        cats = set(CATEGORICAL_COLUMNS)
        pos = lambda f: f["IsOpen"].eq(1) & f["ActualOrderVolume"].gt(0)  # noqa: E731
        mt, mh = pos(ctx["train"]), pos(ctx["hold"])
        self.x, self.xh = prep(ctx["train"].loc[mt], feats, cats), prep(ctx["hold"].loc[mh], feats, cats)
        self.y = np.log1p(ctx["train"].loc[mt, "ActualOrderVolume"].to_numpy(float))
        self.yh = np.log1p(ctx["hold"].loc[mh, "ActualOrderVolume"].to_numpy(float))
        self.hubs = ctx["train"].loc[mt, "HubID"].to_numpy()
        valid = ctx["valid"]
        self.open = valid["IsOpen"].eq(1).to_numpy()
        self.actual = valid["ActualOrderVolume"].to_numpy(float)
        self.xt = prep(valid.loc[self.open], feats, cats)
        self.yt = np.log1p(self.actual[self.open])
        self.feats = feats
        numeric = [c for c in feats if str(self.x[c].dtype) not in ("category", "object", "string")]
        self.numeric = numeric
        med, scale = ridge_scaling(self.x[numeric])
        self.num = lambda f: ((f[numeric].fillna(med) - med) / scale).to_numpy(np.float32)  # noqa: E731
        self.n = len(self.y)


def ridge_scaling(x: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Median (for filling) and scale (std after filling, 0 -> 1) of each numeric column of the training matrix.

    A column that is entirely missing in the training matrix (e.g. the 728-day lag columns for origins less than two years after the
    start of the data) has no median and no scale; it contributes 0 (median 0, scale 1) instead of turning the whole design matrix NaN.
    Columns with at least one value are scaled exactly as before, so the main run is unchanged.
    """
    med = x.median().fillna(0.0)
    scale = x.fillna(med).std().replace(0, 1.0).fillna(1.0)
    return med, scale


def test_metrics(d: Data, pred_open: np.ndarray) -> dict:
    pred = np.zeros(len(d.actual))
    pred[d.open] = np.clip(np.expm1(pred_open), 0, None)
    err = np.log1p(pred) - np.log1p(d.actual)
    zero = d.open & (d.actual == 0)
    var = np.var(np.log1p(d.actual))
    return {"test_rmsle": float(np.sqrt(np.mean(err ** 2))), "test_r2": float(1 - np.mean(err ** 2) / var),
            "test_rmsle_excl_open0": float(np.sqrt(np.mean(err[~zero] ** 2)))}


class LgbModel:
    name = "lgbm"

    def __init__(self, d: Data, rounds: int, cols: list[str] | None = None) -> None:
        self.d, self.rounds, self.cols = d, rounds, cols or d.feats

    def fit(self, idx: np.ndarray, w: np.ndarray | None, seed: int, params: dict | None = None, rounds: int | None = None):
        import lightgbm as lgb
        p = {**LGB, **(params or {})}
        p.setdefault("n_estimators", rounds or self.rounds)
        m = lgb.LGBMRegressor(random_state=seed, n_jobs=self.d.n_jobs, verbosity=-1, **p)
        m.fit(self.d.x.iloc[idx][self.cols], self.d.y[idx], sample_weight=None if w is None else w / w.mean())
        return m

    def predict(self, m, frame: pd.DataFrame) -> np.ndarray:
        return m.predict(frame[self.cols])


class RidgeModel:
    name = "ridge"

    def __init__(self, d: Data, lam: float) -> None:
        self.d, self.lam = d, lam
        self.xn = d.num(d.x)

    def fit(self, idx: np.ndarray, w: np.ndarray | None, seed: int, params: dict | None = None, rounds: int | None = None):
        w = np.ones(len(idx)) if w is None else w / w.mean()
        return weighted_ridge(self.xn[idx], self.d.y[idx], w, self.lam)

    def predict(self, theta: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        return self.d.num(frame) @ theta[:-1] + theta[-1]


def tune(d: Data, n_jobs: int, seed0: int = SEED0) -> tuple[int, float]:
    """Rounds for LightGBM (early stopping on the training-only holdout) and lambda for ridge (grid on the same holdout)."""
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=1500, random_state=seed0, n_jobs=n_jobs, verbosity=-1, **LGB)
    m.fit(d.x, d.y, eval_set=[(d.xh, d.yh)], callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = int(m.best_iteration_ or 1500)
    return rounds, tune_ridge(d)


def tune_ridge(d: Data) -> float:
    """Ridge lambda by grid on the training-only holdout; refuses a non-finite holdout score instead of silently keeping the default."""
    rr, best = RidgeModel(d, 0.0), (np.inf, 1.0)
    allidx = np.arange(d.n)
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        rr.lam = lam
        theta = rr.fit(allidx, None, 0)
        score = float(np.mean((rr.predict(theta, d.xh) - d.yh) ** 2))
        if not np.isfinite(score):
            raise ValueError(f"ridge holdout score is not finite for lambda={lam}: check the design matrix for all-missing columns")
        best = min(best, (score, lam))
    return best[1]


def mean_loss(model, fitted, frame: pd.DataFrame, y: np.ndarray) -> float:
    return float(np.mean((model.predict(fitted, frame) - y) ** 2))


def run_rows(d: Data, model, out: "Writer", reps: int, sizes: list[int], hist_dir: Path, seed0: int = SEED0) -> None:
    allidx = np.arange(d.n)
    if not out.done(model.name, "full", d.n, 0):
        t0 = time.perf_counter()
        xstar = model.fit(allidx, None, seed0)
        t_full = time.perf_counter() - t0
        pt = model.predict(xstar, d.xt)
        out.add(model=model.name, method="full", m=d.n, rep=0, t_train=t_full, t_build=0.0, opt=mean_loss(model, xstar, d.x, d.y),
                test_loss_mean=float(np.mean((pt - d.yt) ** 2)), **test_metrics(d, pt))
        np.save(hist_dir / f"xstar_testpred_{model.name}.npy", pt)
        if model.name == "ridge":
            np.save(hist_dir / "xstar_theta_ridge.npy", xstar)
    row = out.get(model.name, "full", d.n, 0)
    opt, ref_test, pt_star = row["opt"], row["test_loss_mean"], np.load(hist_dir / f"xstar_testpred_{model.name}.npy")
    theta_star = np.load(hist_dir / "xstar_theta_ridge.npy") if model.name == "ridge" else None
    for rep in range(reps):
        seed = rep_seed(seed0, rep)   # seed0 + 1000 * (rep + 1)
        rng = np.random.default_rng(seed)
        s = None
        for method in ("uniform", "hub_stratified", "sensitivity"):
            for m in sizes:
                if out.done(model.name, method, m, rep):
                    continue
                t0 = time.perf_counter()
                extra = {}
                if method == "sensitivity":
                    if s is None:  # five rough models from small uniform samples -> sensitivities (built once per repetition)
                        tb = time.perf_counter()
                        losses, alphas = [], []
                        for t in range(5):
                            r = np.random.default_rng(seed + t)
                            sub = uniform_indices(d.n, max(10_000, d.n // 50), r)
                            if model.name == "lgbm":
                                rough = model.fit(sub, None, seed + t, params=ROUGH, rounds=ROUGH["n_estimators"])
                            else:
                                rough = model.fit(sub, None, seed + t)
                            f = (model.predict(rough, d.x) - d.y) ** 2
                            losses.append(f)
                            alphas.append(float(f.mean() / opt))
                        s = sensitivities(np.vstack(losses))
                        t_sens = time.perf_counter() - tb
                        np.save(hist_dir / f"sens_{model.name}_rep{rep}.npy", (s / s.sum()).astype(np.float32))
                        s_meta = {"S": float(s.sum()), "alpha_max": float(max(alphas))}
                    ts = time.perf_counter()
                    idx, w = sample_coreset(s, m, rng)
                    extra = {**s_meta, "t_build_extra": t_sens, "t_sample": time.perf_counter() - ts}
                elif method == "uniform":
                    idx, w = uniform_indices(d.n, m, rng), None
                else:
                    idx, w = hub_stratified_indices(d.hubs, m, rng), None
                t_build = extra["t_sample"] + extra["t_build_extra"] if method == "sensitivity" else time.perf_counter() - t0
                t1 = time.perf_counter()
                fitted = model.fit(idx, w, seed)
                t_train = time.perf_counter() - t1
                pt = model.predict(fitted, d.xt)
                train_loss = mean_loss(model, fitted, d.x, d.y)
                rec = dict(model=model.name, method=method, m=m, rep=rep, t_build=t_build, t_train=t_train, opt=opt,
                           train_gap=relative_gap(train_loss, opt), test_gap=abs(float(np.mean((pt - d.yt) ** 2)) / opt - 1.0),
                           test_gap_vs_test_star=abs(float(np.mean((pt - d.yt) ** 2)) / ref_test - 1.0),
                           test_pred_l2=relative_l2(pt, pt_star), **test_metrics(d, pt), **{k: v for k, v in extra.items() if k not in ("t_build_extra", "t_sample")})
                if theta_star is not None:
                    rec["param_l2"] = relative_l2(fitted, theta_star)
                out.add(**rec)


def run_cols(d: Data, rounds: int, out: "Writer", reps: int, seed0: int = SEED0) -> None:
    """Rows held fixed at COL_ROWS uniform draws per repetition; vary the number of kept columns."""
    for rep in range(reps):
        seed = col_seed(seed0, rep)   # seed0 + 5000 * (rep + 1)
        rng = np.random.default_rng(seed)
        rows = uniform_indices(d.n, COL_ROWS, rng)
        base = LgbModel(d, rounds)
        t0 = time.perf_counter()
        rough = base.fit(uniform_indices(d.n, 20_000, rng), None, seed, params=ROUGH, rounds=ROUGH["n_estimators"])
        scores = rough.booster_.feature_importance("gain")
        t_scores = time.perf_counter() - t0
        for k in COL_SIZES:
            for method in ("importance", "uniform"):
                if out.done("lgbm_cols", method, k, rep):
                    continue
                t1 = time.perf_counter()
                cols = column_importance_subset(scores, k) if method == "importance" else np.sort(rng.choice(len(d.feats), size=k, replace=False))
                names = [d.feats[i] for i in cols]
                t_build = time.perf_counter() - t1 + (t_scores if method == "importance" else 0.0)
                model = LgbModel(d, rounds, names)
                t2 = time.perf_counter()
                fitted = model.fit(rows, None, seed)
                t_train = time.perf_counter() - t2
                pt = model.predict(fitted, d.xt)
                out.add(model="lgbm_cols", method=method, m=k, rep=rep, t_build=t_build, t_train=t_train, rows_fixed=COL_ROWS, **test_metrics(d, pt))


class Writer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows = pd.read_csv(path).to_dict("records") if path.exists() else []

    def done(self, model: str, method: str, m: int, rep: int) -> bool:
        return self.get(model, method, m, rep) is not None

    def get(self, model: str, method: str, m: int, rep: int) -> dict | None:
        return next((r for r in self.rows if r["model"] == model and r["method"] == method and int(r["m"]) == int(m) and int(r["rep"]) == int(rep)), None)

    def add(self, **row) -> None:
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("proj_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--stage", default="rows,cols")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--fold", type=int, default=MAIN_FOLD, help="test fold (4 = main run, 6 = replication window)")
    ap.add_argument("--seed0", type=int, default=SEED0, help="base seed; per-repetition seeds are derived from it")
    ap.add_argument("--fold-dir", type=Path, default=None, help="folder with fold_<n>_*.csv.gz (default <proj_root>/data/processed/folds)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    root = args.proj_root.resolve()
    sys.path.insert(0, str(root))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    d = Data(root, args.n_jobs, args.fold, args.seed0, args.fold_dir)
    print(f"data ready: P={d.n} rows, {len(d.feats)} features, test={len(d.actual)} rows, load {time.perf_counter() - t0:.0f}s", flush=True)
    tune_path = args.out_dir / "tuned.json"
    if tune_path.exists():
        tuned = json.loads(tune_path.read_text())
        rounds, lam = tuned["rounds"], tuned["lam"]
        if lam is None:   # resume: LightGBM rounds already fixed, ridge lambda still to be chosen on the same holdout
            lam = tune_ridge(d)
            tune_path.write_text(json.dumps({"rounds": rounds, "lam": lam}))
    else:
        rounds, lam = tune(d, args.n_jobs, args.seed0)
        tune_path.write_text(json.dumps({"rounds": rounds, "lam": lam}))
    print(f"tuned on training holdout: rounds={rounds}, ridge lambda={lam}", flush=True)
    import lightgbm, sklearn
    meta = {"fold": args.fold, "seed0": args.seed0, "n_jobs": args.n_jobs, "reps": args.reps, "sizes": args.sizes, "P_rows": d.n, "test_rows": len(d.actual),
            "n_features": len(d.feats), "rounds": rounds, "lam": lam, "loadavg_at_start": list(os.getloadavg()),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__}}
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    out = Writer(args.out_dir / "results.csv")
    sizes = [int(x) for x in args.sizes.split(",")]
    stages = args.stage.split(",")
    if "rows" in stages:
        run_rows(d, LgbModel(d, rounds), out, args.reps, sizes, args.out_dir, args.seed0)
        run_rows(d, RidgeModel(d, lam), out, args.reps, sizes, args.out_dir, args.seed0)
    if "cols" in stages:
        run_cols(d, rounds, out, args.reps, args.seed0)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

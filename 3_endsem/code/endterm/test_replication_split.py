"""Automated checks for the Track A replication (origin 2014-10-03, labels 4 Oct - 14 Nov 2014, seed 20261209).

Run from the repository's 3_endsem folder:

    SHADOWHUB_PROJ=<proj_root> TRACKA_REP_FOLDS=<folder with fold_6_2014-10-03.csv.gz> python -m pytest -q code/endterm

Tests that need the processed project data skip themselves when SHADOWHUB_PROJ is not set; the rest are pure.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "model"))
sys.path.insert(0, str(HERE.parent))
import endterm_exp  # noqa: E402
import replication_report as rr  # noqa: E402
from coreset import sample_coreset, sensitivities  # noqa: E402
from replication import (DEV_FOLD_ORIGINS, HORIZON_DAYS, MAIN_FOLD, MAIN_SEED0, REP_FOLD, REP_FOLD_FILENAME, REP_ORIGIN, REP_SEED0,  # noqa: E402
                         col_seed, development_windows, disjointness_table, holdout_window, label_window, load_manifest, rep_seed, training_split)

PROJ = Path(os.environ["SHADOWHUB_PROJ"]) if os.environ.get("SHADOWHUB_PROJ") else None
FOLDS = Path(os.environ["TRACKA_REP_FOLDS"]) if os.environ.get("TRACKA_REP_FOLDS") else None
needs_data = pytest.mark.skipif(PROJ is None or not (PROJ / "data/processed/training_origin_manifest.csv").exists(), reason="set SHADOWHUB_PROJ")
needs_fold = pytest.mark.skipif(FOLDS is None or not (FOLDS / REP_FOLD_FILENAME).exists(), reason="set TRACKA_REP_FOLDS (fold_6 not built)")
ORIGIN = pd.Timestamp(REP_ORIGIN)
TEST_START, TEST_END = ORIGIN + pd.Timedelta(days=1), ORIGIN + pd.Timedelta(days=HORIZON_DAYS)


# ------------------------------------------------------------------ constants and seeds (pure)


def test_replication_window_is_the_registered_one() -> None:
    assert (REP_FOLD, REP_ORIGIN, REP_SEED0) == (6, "2014-10-03", 20261209)
    assert (TEST_START, TEST_END) == (pd.Timestamp("2014-10-04"), pd.Timestamp("2014-11-14"))
    assert (TEST_END - TEST_START).days + 1 == 42   # same horizon as fold 4


def test_defaults_are_the_main_run() -> None:
    """Without the new flags endterm_exp is the main run: fold 4, seed 20261125, the project's folds folder."""
    assert endterm_exp.SEED0 == MAIN_SEED0 == 20261125 and endterm_exp.MAIN_FOLD == MAIN_FOLD == 4
    args = endterm_exp.build_parser().parse_args(["root", "out"])
    assert (args.fold, args.seed0, args.fold_dir, args.reps, args.n_jobs, args.stage) == (4, 20261125, None, 5, 16, "rows,cols")
    assert args.sizes == "2000,5000,10000,25000,50000,100000,200000"
    for fn, name in ((endterm_exp.Data.__init__, "fold"), (endterm_exp.Data.__init__, "seed0"), (endterm_exp.tune, "seed0"),
                     (endterm_exp.run_rows, "seed0"), (endterm_exp.run_cols, "seed0")):
        default = inspect.signature(fn).parameters[name].default
        assert default == (MAIN_FOLD if name == "fold" else MAIN_SEED0)
    assert inspect.signature(endterm_exp.Data.__init__).parameters["fold_dir"].default is None


def test_seed_derivation_matches_the_main_runs_formula() -> None:
    assert [rep_seed(MAIN_SEED0, r) for r in range(5)] == [MAIN_SEED0 + 1000 * (r + 1) for r in range(5)]
    assert [col_seed(MAIN_SEED0, r) for r in range(5)] == [MAIN_SEED0 + 5000 * (r + 1) for r in range(5)]
    src = inspect.getsource(endterm_exp.run_rows) + inspect.getsource(endterm_exp.run_cols)
    assert "rep_seed(seed0, rep)" in src and "col_seed(seed0, rep)" in src   # the run really uses these helpers


def _stage_seeds(seed0: int, reps: int = 5) -> tuple[list[int], list[int]]:
    """Integer seeds drawn by the row stage (per-rep seed and its five rough-model seeds +t) and by the column stage."""
    rows = [rep_seed(seed0, r) + t for r in range(reps) for t in range(5)]
    cols = [col_seed(seed0, r) for r in range(reps)]
    return rows, cols


def test_seeds_differ_from_the_main_run_and_across_reps() -> None:
    (main_rows, main_cols), (rep_rows, rep_cols) = _stage_seeds(MAIN_SEED0), _stage_seeds(REP_SEED0)
    assert len(set(rep_rows)) == len(rep_rows) and len(set(rep_cols)) == len(rep_cols)       # distinct across reps within each stage
    assert len({rep_seed(REP_SEED0, r) for r in range(5)}) == 5
    assert not (set(main_rows) | set(main_cols) | {MAIN_SEED0}) & (set(rep_rows) | set(rep_cols) | {REP_SEED0})   # nothing shared with the main run
    # Inherited from the main run's derivation (kept: the replication must use the same one): row rep 4 and column rep 0 share the
    # integer seed0 + 5000. They feed different draws (2k-200k rows vs 200k rows, different consumers) and the stages are analysed apart.
    assert set(rep_rows) & set(rep_cols) == {REP_SEED0 + 5000} and set(main_rows) & set(main_cols) == {MAIN_SEED0 + 5000}
    # the sampling streams really differ: same method, same size, different seed -> different draws
    a = np.random.default_rng(rep_seed(REP_SEED0, 0)).choice(10_000, 50, replace=False)
    b = np.random.default_rng(rep_seed(MAIN_SEED0, 0)).choice(10_000, 50, replace=False)
    c = np.random.default_rng(rep_seed(REP_SEED0, 1)).choice(10_000, 50, replace=False)
    assert not np.array_equal(a, b) and not np.array_equal(a, c)


# ------------------------------------------------------------------ weights (pure)


class _FakeData:
    """The few attributes LgbModel / RidgeModel read from endterm_exp.Data."""

    def __init__(self, n: int = 400) -> None:
        rng = np.random.default_rng(0)
        self.x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
        self.y = (self.x["a"] * 2 - self.x["b"]).to_numpy()
        self.n_jobs, self.feats, self.n = 2, ["a", "b"], n
        self.num = lambda f: f[["a", "b"]].to_numpy(np.float32)  # noqa: E731


def test_coreset_weights_reach_the_fits_normalised_to_mean_one(monkeypatch) -> None:
    import lightgbm as lgb

    d = _FakeData()
    s = sensitivities(np.random.default_rng(1).random((5, d.n)) ** 3)
    idx, w = sample_coreset(s, 150, np.random.default_rng(2))
    assert (w > 0).all() and w.mean() != pytest.approx(1.0)   # raw 1/(m p_i) weights are not normalised
    seen: dict[str, np.ndarray] = {}
    real_fit = lgb.LGBMRegressor.fit

    def spy(self, X, y, sample_weight=None, **kw):
        seen["lgb"] = None if sample_weight is None else np.asarray(sample_weight)
        return real_fit(self, X, y, sample_weight=sample_weight, **kw)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    endterm_exp.LgbModel(d, rounds=3).fit(idx, w, seed=0)
    assert seen["lgb"] is not None and seen["lgb"].mean() == pytest.approx(1.0) and len(seen["lgb"]) == 150
    assert np.allclose(seen["lgb"] / seen["lgb"][0], w / w[0])   # normalised, same relative weights
    monkeypatch.setattr(endterm_exp, "weighted_ridge", lambda x, y, wt, lam: (seen.__setitem__("ridge", wt), np.zeros(x.shape[1] + 1))[1])
    endterm_exp.RidgeModel(d, 0.1).fit(idx, w, seed=0)
    assert seen["ridge"].mean() == pytest.approx(1.0) and np.allclose(seen["ridge"] / seen["ridge"][0], w / w[0])
    endterm_exp.RidgeModel(d, 0.1).fit(idx, None, seed=0)       # unweighted fit uses weights of exactly 1
    assert np.array_equal(seen["ridge"], np.ones(150))


def test_ridge_scaling_survives_all_missing_columns_and_keeps_the_old_formula() -> None:
    """The replication's training set has two columns that are entirely missing (the 728-day lags); the first ridge run turned NaN."""
    rng = np.random.default_rng(3)
    ok = pd.DataFrame({"a": rng.normal(5, 2, 300), "b": rng.integers(0, 4, 300).astype(float), "const": np.full(300, 7.0)})
    ok.loc[::7, "a"] = np.nan
    old_med = ok.median()
    old_scale = ok.fillna(old_med).std().replace(0, 1.0)
    med, scale = endterm_exp.ridge_scaling(ok)
    assert med.equals(old_med) and scale.equals(old_scale)          # no all-missing column: exactly the main run's scaling
    broken = ok.assign(lag728=np.nan)
    med, scale = endterm_exp.ridge_scaling(broken)
    assert med["lag728"] == 0.0 and scale["lag728"] == 1.0 and np.isfinite(med).all() and np.isfinite(scale).all()
    z = ((broken.fillna(med) - med) / scale).to_numpy(np.float32)
    assert np.isfinite(z).all() and (z[:, -1] == 0).all()


def test_tune_ridge_returns_a_grid_value_and_refuses_a_non_finite_score() -> None:
    d = _FakeData()
    d.xh, d.yh = d.x.iloc[:100].copy(), d.y[:100].copy()
    assert endterm_exp.tune_ridge(d) in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    d.xh.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        endterm_exp.tune_ridge(d)


# ------------------------------------------------------------------ the registered criteria (pure, uses the main run's CSV)


def test_every_criterion_holds_on_the_main_run_and_can_fail() -> None:
    main = pd.read_csv(rr.MAIN_RESULTS)
    assert (rr.evaluate(main)["result"] == "PASS").all()                       # the criteria are the report's own claims
    broken = main.copy()
    swap = {"uniform": "sensitivity", "sensitivity": "uniform"}
    rows = broken["model"].isin(["lgbm", "ridge"]) & broken["method"].isin(swap)
    broken.loc[rows, "method"] = broken.loc[rows, "method"].map(swap)          # label swap: the coreset now looks worse
    res = rr.evaluate(broken).set_index("id")["result"]
    assert res["A1"] == "FAIL" and res["A2"] == "FAIL"
    assert len(rr.CRITERIA) == len({c.cid for c in rr.CRITERIA})


# ------------------------------------------------------------------ window disjointness (processed manifest)


@needs_data
def test_replication_window_is_disjoint_from_every_development_window_and_holdout() -> None:
    manifest = load_manifest(PROJ)
    rep = label_window("replication test labels", ORIGIN)
    windows = development_windows(manifest)
    assert len(windows) == 11 and any("main run" in w.name for w in windows)
    for w in windows:
        assert not rep.overlaps(w), f"replication window overlaps {w.name}: {w.start.date()}..{w.end.date()}"
    # the gaps: after fold 5's labels, and at least six weeks before fold 1's origin
    assert (rep.start - label_window("f5", DEV_FOLD_ORIGINS[5]).end).days >= 42
    assert (pd.Timestamp(DEV_FOLD_ORIGINS[1]) - rep.end).days >= 42
    # the replication's own tuning holdout is a training-side window, also disjoint
    train, hold = training_split(manifest, ORIGIN)
    assert not rep.overlaps(holdout_window("replication holdout", hold))
    # there is no training origin whose labels reach the test window
    assert (train["target_end"] <= ORIGIN).all() and (hold["target_end"] <= ORIGIN).all()


@needs_data
def test_overlap_with_the_r1_design_study_is_on_record() -> None:
    """The replication window is free of every Track A / forecaster development window, but one validation window of the earlier R1
    design study (Track B; 2014-09-17 + 48 days) covers its first 32 days. R1 chose nothing in Track A; the overlap is recorded here."""
    table = disjointness_table(load_manifest(PROJ))
    is_r1 = table["kind"].str.startswith("R1")
    assert (table.loc[~is_r1, "overlap_days_with_replication"] == 0).all()
    hit = table[is_r1 & (table["overlap_days_with_replication"] > 0)]
    assert list(hit["window"]) == ["R1 design study window (origin 2014-09-17)"] and int(hit["overlap_days_with_replication"].iloc[0]) == 32


@needs_data
def test_training_split_helper_equals_the_real_loader() -> None:
    """replication.training_split must be the rule of exp_runner.load_origins + split_holdout, for the main run and the replication."""
    from exp_runner import load_origins, split_holdout

    manifest = load_manifest(PROJ)
    for origin in (DEV_FOLD_ORIGINS[4], REP_ORIGIN):
        train, hold = split_holdout(load_origins(PROJ, pd.Timestamp(origin), ["HubID", "Date"]))
        helper_train, helper_hold = training_split(manifest, origin)
        assert sorted(train["_origin"].unique()) == sorted(helper_train["origin"]) and list(hold["_origin"].unique()) == list(helper_hold["origin"])
    train, hold = training_split(manifest, REP_ORIGIN)
    fold1_train, fold1_hold = training_split(manifest, DEV_FOLD_ORIGINS[1])    # the replication's training matrix is fold 1's
    assert list(train["origin"]) == list(fold1_train["origin"]) and list(hold["origin"]) == list(fold1_hold["origin"])
    assert str(train["origin"].min().date()) == "2013-06-30" and str(train["origin"].max().date()) == "2014-04-06" and str(hold["origin"].iloc[0].date()) == "2014-05-18"


@needs_data
@needs_fold
def test_train_holdout_test_rows_are_disjoint_and_ordered_in_time() -> None:
    from exp_runner import load_origins, split_holdout

    train, hold = split_holdout(load_origins(PROJ, ORIGIN, ["HubID", "Date"]))
    test = pd.read_csv(FOLDS / REP_FOLD_FILENAME, usecols=["HubID", "Date", "ForecastOrigin"], parse_dates=["Date", "ForecastOrigin"])
    # every training label date < holdout start (purge) and < test start; every holdout label date < test start
    assert train["Date"].max() < hold["Date"].min() and hold["Date"].max() < TEST_START and train["Date"].max() < TEST_START
    assert (train["_origin"] + pd.Timedelta(days=HORIZON_DAYS) < hold["_target_start"].iloc[0]).all()
    key = lambda f: set(zip(f["HubID"].to_numpy(), f["Date"].to_numpy()))  # noqa: E731
    k_train, k_hold, k_test = key(train), key(hold), key(test)
    assert not k_train & k_hold and not k_train & k_test and not k_hold & k_test
    assert len(k_test) == len(test) == 39_270 and test["Date"].min() == TEST_START and test["Date"].max() == TEST_END
    assert (test["ForecastOrigin"] == ORIGIN).all()


# ------------------------------------------------------------------ the fold file uses no data after the origin


@needs_fold
def test_fold_file_history_stops_at_the_origin() -> None:
    f = pd.read_csv(FOLDS / REP_FOLD_FILENAME, parse_dates=["Date", "ForecastOrigin", "HistoryStartDate", "HistoryLastDate"])
    assert (f["ForecastOrigin"] == ORIGIN).all() and f["HistoryLastDate"].max() <= ORIGIN and (f["HistoryLastDate"] <= f["ForecastOrigin"]).all()
    assert f["Horizon"].between(1, HORIZON_DAYS).all() and ((f["Date"] - f["ForecastOrigin"]).dt.days == f["Horizon"]).all()
    for lag in (7, 14, 28, 42, 364, 728):   # a target lag may only be "available" when its source date is on or before the origin
        usable = f[f[f"TargetLag{lag}D_Available"] == 1]
        assert ((usable["Date"] - pd.Timedelta(days=lag)) <= ORIGIN).all()
        assert f.loc[(f["Date"] - pd.Timedelta(days=lag)) > ORIGIN, f"Orders_TargetLag{lag}D"].isna().all()
    # the ~180 hubs without data from 1 Jul to 31 Dec 2014 have no test rows: the block has 935 hubs x 42 days
    assert f["HubID"].nunique() == 935 and len(f) == 935 * 42
    assert f["HistoryDaysSinceLastObservation"].max() < 30      # every hub in the block was observed in the weeks before the origin
    assert f["WasClosedForRenovation2014"].eq(0).all()          # that flag only switches on for origins from 2015-01-01


@pytest.fixture(scope="module")
def raw_subset():
    if PROJ is None:
        pytest.skip("set SHADOWHUB_PROJ")
    from src.eda_pipeline import Paths, load_raw  # the project's own pipeline (code/src is identical to the project's src)

    if not (Paths(PROJ).raw / "orders_train.csv").exists():
        pytest.skip("raw files not found under SHADOWHUB_PROJ")
    frames = load_raw(Paths(PROJ))
    train = frames["train"]
    in_gap = set(train.loc[train["Date"].between("2014-07-01", "2014-12-31"), "HubID"])
    gap_hubs = sorted(set(train["HubID"]) - in_gap)[:6]            # hubs with no rows in the second half of 2014
    keep = sorted(in_gap)[:44] + gap_hubs
    return train[train["HubID"].isin(keep)].reset_index(drop=True), frames["metadata"], keep, gap_hubs


def test_features_do_not_change_when_sales_after_the_origin_are_perturbed(raw_subset, monkeypatch) -> None:
    """Same style as the pipeline's leakage test, but stronger: sales and sessions after the origin change in the history AND the future frame."""
    from src.eda_pipeline import build_forecast_frame

    monkeypatch.setenv("ALLOW_INCOMPLETE_BLOCK", "1")
    train, metadata, _, gap_hubs = raw_subset
    assert len(gap_hubs) > 0
    original = build_forecast_frame(train, train.copy(), metadata, ORIGIN)
    perturbed = train.copy()
    after = perturbed["Date"] > ORIGIN
    perturbed.loc[after, "OrderVolume"] = perturbed.loc[after, "OrderVolume"] + 999_999
    perturbed.loc[after, "AppSessions"] = perturbed.loc[after, "AppSessions"] + 99_999
    mutated = build_forecast_frame(perturbed, perturbed.copy(), metadata, ORIGIN)
    features = [c for c in original if not c.startswith("Actual")]
    assert "ActualOrderVolume" in original and not np.allclose(original["ActualOrderVolume"], mutated["ActualOrderVolume"])  # the perturbation did bite
    pd.testing.assert_frame_equal(original[features], mutated[features], check_dtype=True)
    assert set(original["HubID"]).isdisjoint(gap_hubs)       # hubs with no 2H-2014 data have no test rows
    assert original["Date"].min() == TEST_START and original["Date"].max() == TEST_END


@needs_fold
def test_fold_file_equals_a_fresh_pipeline_build_on_a_hub_subset(raw_subset, monkeypatch) -> None:
    """The stored fold is what the project's pipeline produces from the raw files (checked on a 50-hub subset)."""
    from src.eda_pipeline import build_forecast_frame

    monkeypatch.setenv("ALLOW_INCOMPLETE_BLOCK", "1")
    train, metadata, keep, _ = raw_subset
    fresh = build_forecast_frame(train, train.copy(), metadata, ORIGIN)
    stored = pd.read_csv(FOLDS / REP_FOLD_FILENAME, parse_dates=["Date", "ForecastOrigin", "HistoryStartDate", "HistoryLastDate"])
    stored = stored[stored["HubID"].isin(keep)].sort_values(["Date", "HubID"]).reset_index(drop=True)
    assert list(stored.columns) == list(fresh.columns) and len(stored) == len(fresh)
    pd.testing.assert_frame_equal(stored, fresh, check_dtype=False, rtol=1e-9, atol=1e-9)

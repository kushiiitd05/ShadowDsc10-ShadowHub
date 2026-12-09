# Track A replication on an untouched window: pre-registration

Written 9 Dec 2026 and committed **before any replication score was computed**. Nothing below may be changed after the run;
if something has to change, the change goes into the results note as a labelled deviation.

## 1. Why this replication

Track A (Plots 1-5, the sensitivity histogram, total sensitivity S, slopes, speed-ups, column sampling) is scored on **fold 4**
(labels 9 May - 19 Jun 2015). Fold 4 was also one of the four development folds used to choose the forecaster, including Track A's
model `cs02`. The leakage check (`results/experiment_ledger.md`, section E) re-took every fold-4 decision without fold 4 and none
changed, and no fold-4 label enters any end-term fit, sampling probability, number of rounds, ridge lambda or column choice. Even so,
fold 4 is not an untouched test set. We keep the fold-4 results (they are a retrospective test) and **add a replication of the whole
Track A experiment on a labelled window that no development decision scored**. The replication changes the test window and the seeds;
the experiment code path, settings, models, methods, sizes and loss are the main run's.

## 2. The window

| | |
|---|---|
| Test origin | **2014-10-03** (history up to and including that day) |
| Test labels | **4 Oct - 14 Nov 2014**, 42 days, same horizon as fold 4 |
| Fold file | `fold_6_2014-10-03.csv.gz`, built with the project's own pipeline (`python -m src.eda_pipeline build-one`, via `code/endterm/build_replication_fold.py`) into a new folder; no existing fold or origin file was touched |
| Rows | 39,270 = **935 hubs** x 42 days, 347 columns (the same 347 as fold 4), sha256 `3b25ca652667dcb94fa95284add9ee07ddfedf5fc4bb63a82b76ac133bf19618` |
| Why 935 hubs | about 180 hubs have no rows from 1 Jul to 31 Dec 2014 (a known gap in the source data), so the block is not a full 1,115 x 42 grid; the pipeline's `ALLOW_INCOMPLETE_BLOCK=1` switch, the one that built fold 5, builds it. Hubs without data have no test rows and are not imputed |
| Features | history up to the origin only; `HistoryLastDate` is 2014-10-03 in every row, and target lags are only filled when their source date is on or before the origin (tests below) |

Before this note was written I looked at the fold file's row, hub and column counts, the share of open days (84.7%) and the number
of open-but-zero rows (0), so `test_rmsle_excl_open0` equals `test_rmsle` in this window. I computed no model score and no loss on it.

### Disjointness evidence (computed in code: `code/endterm/replication.py`, asserted in `test_replication_split.py`)

The replication test window (4 Oct - 14 Nov 2014) against every window on which a forecaster decision or Track A's rounds/lambda
was scored or early-stopped. Overlap 0 days everywhere in the first two groups.

| Window | Dates | Gap to replication (days) |
|---|---|---|
| fold 5 labels (season-matched fold) | 20 Jun - 31 Jul 2014 | 65 |
| fold 5 tuning holdout (`split_holdout`) | 5 May - 15 Jun 2014 | 111 |
| fold 1 tuning holdout; replication's own tuning holdout | 19 May - 29 Jun 2014 | 97 |
| fold 1 labels; fold 2 tuning holdout | 3 Jan - 13 Feb 2015 | 50 |
| fold 2 labels; fold 3 tuning holdout | 14 Feb - 27 Mar 2015 | 92 |
| fold 3 labels; fold 4 tuning holdout = **Track A main-run holdout** | 28 Mar - 8 May 2015 | 134 |
| fold 4 labels (the main run's test window) | 9 May - 19 Jun 2015 | 176 |

The window starts 65 days after fold 5's labels end and ends 49 days before fold 1's origin (2015-01-02), which exceeds the six
weeks asked for. `development_windows()` builds the list from the project's training-origin manifest and `exp_runner.split_holdout`
itself, and `training_split()` is checked against the real loader (`load_origins` + `split_holdout`) for the main run and the
replication.

**One overlap that is on record, not a failure of the check above.** A different study, the design study behind R1 (a Track B
component; `code/model/b50/recipe/round3.py`, `round4.py`, `round6.py`), used six validation windows of 48 days after the origins
2014-06-13, 2014-07-31, 2014-09-17, 2015-01-20, 2015-03-09 and 2015-04-26. The window after 2014-09-17 (18 Sep - 4 Nov 2014) covers
the first **32 days** of the replication test window. That study chose R1's recipe, not `cs02`, ridge, the rounds, lambda, the
sensitivities or the columns, and `docs/B50_PROVENANCE.md` already says Track A is unaffected by it. So the replication is clean
for Track A, but it is not clean for B50: **do not use this window to score B50**. A test records the overlap (32 days, one window).

## 3. Training rule

Exactly the main run's rule, moved to the new origin. Training origins are those whose 42-day label window ends on or before the
test origin; the last of them is the training-only tuning holdout; origins whose label windows reach the holdout labels are purged
(`exp_runner.load_origins` and `split_holdout`, unchanged).

* Eligible origins: the 24 of the training-origin manifest from 2013-06-30 to 2014-05-18 (labels up to 29 Jun 2014). There are no
  complete origins between 2014-05-18 and 2015-01-02, because of the data gap.
* **Training origins: 21** (2013-06-30 ... 2014-04-06, labels 1 Jul 2013 - 18 May 2014). **Tuning holdout: 2014-05-18** (labels
  19 May - 29 Jun 2014). Purged: 2014-04-20 and 2014-05-04. This is the same training matrix that fold 1 uses.
* Consequences, stated now: the training set is smaller than the main run's 1,133,640 rows (21 origins instead of 29, so about 0.8
  million rows; the exact figure is reported after the run), the history is shorter (training labels cover 1 Jul 2013 - 18 May 2014,
  so the test window's season, October-November, appears once in training, in 2013), and the last label of any training or
  holdout row is 29 Jun 2014, **96 days before the test origin** (main run: the holdout ends on the test origin itself, 0 days).
* Hub target encoding is cross-fitted on the training rows with the run's seed, as in the main run.
* **Tuning.** `tune()` is unchanged: LightGBM rounds by early stopping (patience 100, at most 1,500 rounds) on the tuning
  holdout, ridge lambda by grid {1e-4 ... 1} on the same holdout. No test row is used.

## 4. Settings, all identical to the main run

LightGBM recipe `cs02` (`LGB`: learning rate 0.05, 63 leaves, min child 80, row bagging 0.85 every iteration, feature fraction 0.2,
L2 1.0); rough models (`ROUGH`: 60 trees, 15 leaves, learning rate 0.1) fitted on uniform samples of max(10,000, n/50) rows, five
per repetition; ridge with intercept unpenalised; models LightGBM and ridge; methods uniform / hub-stratified / sensitivity coreset;
sizes 2,000, 5,000, 10,000, 25,000, 50,000, 100,000, 200,000; column stage with k in {10, 20, 40, 80, 160} at 200,000 uniform rows,
importance versus random columns; loss = squared error on log1p(volume) over open rows with positive volume; weights normalised to
mean 1 inside every fit; the test RMSLE covers all rows of the block (closed days predicted 0), as in the main run; 5 repetitions;
`--n-jobs 16`. Library versions are those of the main run (LightGBM 4.7.0, pandas 2.3.3, numpy 1.25.2, scikit-learn 1.7.2).

**Seeds.** `SEED0 = 20261209` (main run: 20261125). Per repetition `r = 0..4`: row-stage seed `SEED0 + 1000 (r + 1)` with rough-model
seeds `seed + t`, t = 0..4; column-stage seed `SEED0 + 5000 (r + 1)`; the full fit and the tuning use `SEED0`. The derivation is
the main run's and now lives in `replication.rep_seed` / `col_seed`. One property inherited from it, found while testing: row
repetition 4 and column repetition 0 share the integer `SEED0 + 5000` (also in the main run). They feed different draws and
different stages, so no repetition within a stage repeats another.

## 5. Replication criteria

Every statistic is a **median over the 5 repetitions at one size** (as in the report). "Beats" means a strictly lower median test
RMSLE. The thresholds quote the report's own number where the claim is a number, widened by the stated tolerance where the claim is
about the size of an effect. The criteria are coded in `code/endterm/replication_report.py` and **all 24 hold on the main run's
results** (`test_replication_split.py`), so each one is a faithful reading of a claim that the report makes for fold 4.

| ID | Report claim (Track A sections of `report/main.tex`) | Rule | Headline |
|---|---|---|---|
| A1 | the 50k coreset beats uniform (Plot 1 table: -0.0032) | LightGBM: coreset < uniform at m = 50k | yes |
| A2 | beats uniform "at every mid size" (abstract; Plot 1 caption: 5k to 100k) | coreset < uniform at 5k, 10k, 25k, 50k and 100k (all five) | yes |
| A3 | "wins from 5k to 200k rows" | coreset < uniform at 200k | |
| A4 | at 2k the coreset "ties or loses" | coreset - uniform at 2k >= -0.002 | |
| A5 | hub-stratified "no better than uniform" | mean over 7 sizes of (hub-stratified - uniform) >= -0.001 | |
| A6 | a 50k coreset (4.4% of rows) is close to the full model (within 0.0048, 4.7%) | (coreset 50k - full) / full <= 0.10 | yes |
| A7 | uniform needs 100k-200k rows for the coreset's 50k error | uniform at 100k >= coreset at 50k | |
| A8 | the tree model is 36% lower in RMSLE than ridge | full LightGBM <= 0.8 x full ridge | |
| B1 | ridge: all methods within 0.003 of the full model from 5k rows | max abs(median - full ridge) over methods and sizes >= 5k is <= 0.005 | |
| B2 | ridge: the build costs more than the full fit; sampling saves nothing | ridge coreset build + train > full ridge fit at every size | |
| C1 | importance-chosen columns beat random columns | importance < random at every k in {10, 20, 40, 80, 160} | yes |
| C2 | fewer than half the columns carry almost all of the signal | importance within 7% (k = 160) and 15% (k = 40) of the full model | |
| D1 | S in [2, 6] for both models | every repetition and size: 2 <= S <= 6 | yes |
| D2 | rough LightGBM models are rough (alpha_max 2.45), a 20k-row ridge is almost optimal (1.01) | median alpha_max: LightGBM >= 1.5, ridge <= 1.1 | |
| E1 | Plot 3 (LightGBM): the coreset's training-loss gap is lower at every size | coreset < uniform at all 7 sizes | |
| E2 | Plot 5 (LightGBM): the coreset's predictions are closer to x* at every size | coreset < uniform at all 7 sizes | |
| E3 | gaps fall with m: all log-log slopes of Plots 3 and 5 are negative | 8 slopes (2 models x 2 methods x Plots 3, 5) all < 0 | yes |
| E4 | Plot 3 (LightGBM): the coreset closes the gap faster (-0.59 vs -0.48) | coreset slope < uniform slope | |
| E5 | ridge: parameter error falls at about half the rate of the loss gap (0.66 vs 0.5) | ridge coreset slope ratio Plot 5 / Plot 3 in [0.25, 0.75] | |
| E6 | for trees the ratio is smaller than for ridge (0.33 vs 0.66) | LightGBM ratio < ridge ratio | |
| E7 | ridge: the coreset helps the training gap at small sizes (0.030 vs 0.084 at 2k) | ridge train gap: coreset < uniform at 2k | |
| F1 | the 50k coreset is 2.75x faster than the full fit including its build | LightGBM coreset speed-up at 50k in (1, 10) | yes |
| F2 | uniform is always faster than the coreset (no build) | LightGBM uniform speed-up > coreset speed-up at 2k-100k | |
| F3 | the coreset is faster than the full fit from 10k to 200k | LightGBM coreset speed-up > 1 at 10k, 25k, 50k, 100k, 200k | |

Speed-up = T_full / (T_build + T_train), as in the report; timings come from a shared server, so the F criteria are the weakest
(the load average is logged in `run_meta.json`).

**Decision rule.** The Track A headline **replicates** if all seven headline criteria (A1, A2, A6, C1, D1, E3, F1) pass. If A1 or
A2 fails, the claim "the sensitivity coreset beats uniform sampling" is reported as **not replicated** on this window, with the
sizes at which it did hold. The supporting criteria are reported one by one; none is re-weighted, dropped or re-tolerated after the
run. A FAIL stays a FAIL in the results note, with the numbers.

**Descriptive statistics, not criteria** (written to `secondary_stats_coreset_vs_uniform.csv` and `comparison_vs_fold4.csv`): per
size, the coreset-minus-uniform difference of means and medians, whether the min-max bands overlap, the share of (coreset rep,
uniform rep) pairs in which the coreset is lower, and an exact one-sided permutation p-value (5 versus 5, uncorrected for 7 sizes).
Fold 4's own numbers are shown next to the replication's with no pass/fail on the difference.

**What will not be done.** No second seed, window or tuning pass if the result is unwelcome; a crashed run is resumed with the same
seeds (the runner skips finished keys), not restarted with new ones; no criterion is added, removed or re-tolerated after the run.

## 6. Automated checks (`code/endterm/test_replication_split.py`, run in the project's environment)

Replication window disjoint from all development windows and holdouts (and the R1 overlap on record); `training_split` equals the
real loader; training, holdout and test rows are disjoint by (hub, date), every training label date is before the holdout start and
the test start, and every holdout label date is before the test start; the fold file's history stops at the origin; perturbing sales
and sessions after 2014-10-03 in both the history and the future frame (a 50-hub copy including hubs from the gap) leaves every
fold feature unchanged; the stored fold equals a fresh build by the pipeline on that subset; the defaults of `endterm_exp.py` are
the main run's (fold 4, seed 20261125); the replication seeds differ from the main run's and across repetitions; weighted-sampling
weights reach every fit normalised to mean 1; every criterion above holds on the main run and can fail.

## 7. Outputs (new paths only)

`results/trackA_replication_2014autumn/` (`results.csv`, `speedup.csv`, `slopes_and_S.txt`, `sensitivity_summary.csv`,
`comparison_vs_fold4.csv`, `criteria_results.csv`, `secondary_stats_coreset_vs_uniform.csv`, `tuned.json`, `run_meta.json`,
`disjointness_evidence.csv`, `fold6_build_info.json`), figures `figures/trackA_rep_*`, and `docs/TRACKA_REPLICATION_RESULTS.md`.
The fold-4 results and figures are not overwritten.

## 8. Limitations that the results note will state

Shorter training history and a three-month gap between the last training label and the test origin (section 3); about 180 hubs
missing in late 2014 (935 of 1,115 hubs are scored); a different season (October-November against May-June), with different
promotion and holiday content; the window **was seen as training or history data by the development models** (the features of
folds 1-4 and the 365/730-day TabPFN-TS contexts read October-November 2014 sales as history, and the ledger's "summer-2014
incomplete origins" experiment used origins from the gap period, which I have not checked label by label) **but never as an
evaluation target of Track A**; the R1 overlap of section 2; one window and five repetitions; and this is a retrospective
replication on the same source data, pipeline and model family, **not an independent test on fresh data**.

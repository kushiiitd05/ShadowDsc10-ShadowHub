# Track A replication on an untouched window: results

Pre-registration: `docs/TRACKA_REPLICATION_PREREG.md` (commit `5679072`, written before any replication score was computed).
Run on 9 Dec 2026. All numbers below are in `results/trackA_replication_2014autumn/`; figures are `figures/trackA_rep_*`.

## Verdict

**The Track A headline does not fully replicate: 20 of 24 pre-registered criteria pass, and 5 of the 7 headline criteria pass.
The two that fail are the ones that carry the report's main message about sampling: the sensitivity coreset did *not* beat uniform
sampling at every mid size, and at the headline size of 50,000 rows it was slightly worse (+0.0008 RMSLE) instead of better
(fold 4: -0.0032).** What replicates is the machinery and its structure (S, slopes, the coreset's closer fit to the full model, the
column result, the speed-up, the tree-over-ridge gap). What does not replicate is the coreset's advantage in held-out RMSLE at
25k-100k rows, and the claim that sampling barely matters for ridge.

## What was run

| | Main run (fold 4) | Replication |
|---|---|---|
| Test labels | 9 May - 19 Jun 2015 | 4 Oct - 14 Nov 2014 (origin 2014-10-03) |
| Test rows (hubs) | 46,830 (1,115) | 39,270 (935) |
| Training rows P (origins) | 1,133,640 (29) | 820,474 (21: 2013-06-30 ... 2014-04-06) |
| Tuning holdout | origin 2015-03-27 | origin 2014-05-18 (labels 19 May - 29 Jun 2014) |
| LightGBM rounds (`tune()`) | 1,184 | 844 |
| Ridge lambda (`tune()`) | 0.1 | 0.0001 (smallest value of the grid; see "Incident") |
| Seed | 20261125 | 20261209 |
| Full LightGBM / ridge test RMSLE | 0.1022 / 0.1592 | **0.0932 / 0.1493** |
| Full fit time, LightGBM / ridge | 59.7 s / 4.3 s | 64.1 s / 4.2 s |

Settings, models, methods, sizes, loss, weights, repetitions (5) and `--n-jobs 16` as pre-registered. Wall-clock for the scored run:
2,019 s for the first segment (LightGBM rows stage, then the ridge crash) plus 1,093 s for the resumed segment (ridge rows, columns), 3,112 s
(51.9 min) in all, plus about a minute to build the fold. The server was shared: load average 29.5 at the start of the first
segment and 41.3 at the start of the second. `results/trackA_replication_2014autumn/run_meta.json` has the versions (LightGBM 4.7.0,
pandas 2.3.3, numpy 1.25.2, scikit-learn 1.7.2). The replication test window is disjoint from every Track A development window
and holdout (`disjointness_evidence.csv`, asserted by `test_replication_split.py`).

## Criteria, PASS or FAIL against the pre-registration

| ID | Rule (pre-registered) | Replication: observed | Fold 4: observed | Result |
|---|---|---|---|---|
| A1 (headline) | LightGBM median test RMSLE, coreset < uniform at m = 50k | coreset 0.0984 vs uniform 0.0976 (diff +0.0008) | coreset 0.1070 vs uniform 0.1102 (diff -0.0032) | **FAIL** |
| A2 (headline) | coreset < uniform at all of 5k, 10k, 25k, 50k, 100k | coreset-uniform at 5k,10k,25k,50k,100k: -0.0026, -0.0018, 0.0005, 0.0008, -0.0011 | coreset-uniform at 5k,10k,25k,50k,100k: -0.0024, -0.0017, -0.0024, -0.0032, -0.0041 | **FAIL** |
| A3 | coreset < uniform at m = 200k | coreset 0.0942 vs uniform 0.0971 (diff -0.0030) | coreset 0.1045 vs uniform 0.1055 (diff -0.0010) | PASS |
| A4 | coreset - uniform at 2k >= -0.002 | coreset-uniform at 2k +0.0004 | coreset-uniform at 2k +0.0021 | PASS |
| A5 | mean over the 7 sizes of (hub-stratified - uniform) >= -0.001 | mean over 7 sizes of hub-stratified-uniform -0.0005 | mean over 7 sizes of hub-stratified-uniform +0.0006 | PASS |
| A6 (headline) | (coreset 50k - full) / full <= 0.1 | coreset 50k 0.0984, full 0.0932, gap +0.0052 = 5.6% | coreset 50k 0.1070, full 0.1022, gap +0.0049 = 4.8% | PASS |
| A7 | uniform at 100k >= coreset at 50k | coreset 50k 0.0984 vs uniform 100k 0.0967 | coreset 50k 0.1070 vs uniform 100k 0.1099 | **FAIL** |
| A8 | full LightGBM RMSLE <= 0.8 x full ridge RMSLE | LightGBM 0.0932 vs ridge 0.1493: 37.6% lower | LightGBM 0.1022 vs ridge 0.1592: 35.8% lower | PASS |
| B1 | max |median - full ridge| over methods and sizes >= 5k <= 0.005 | largest |median - full ridge 0.1493| over 3 methods x sizes >= 5k: 0.0297 | largest |median - full ridge 0.1592| over 3 methods x sizes >= 5k: 0.0037 | **FAIL** |
| B2 | ridge coreset build + train > full ridge fit time at every size | ridge full fit 4.23 s; coreset build+train 20.18-21.50 s | ridge full fit 4.32 s; coreset build+train 18.62-19.81 s | PASS |
| C1 (headline) | importance < random in median test RMSLE at every k in {10, 20, 40, 80, 160} | importance vs random at k=10,20,40,80,160: 0.1017/0.1949, 0.0976/0.1949, 0.0950/0.1285, 0.0949/0.1273, 0.0926/0.1035 | importance vs random at k=10,20,40,80,160: 0.1324/0.2316, 0.1204/0.1658, 0.1102/0.1770, 0.1087/0.1248, 0.1058/0.1129 | PASS |
| C2 | importance columns within 7% (k=160) and 15% (k=40) of the full model | importance columns above full (0.0932): k=160 -0.6%, k=40 2.0% | importance columns above full (0.1022): k=160 3.6%, k=40 7.9% | PASS |
| D1 (headline) | every repetition and size: 2 <= S <= 6 (also enforced by test_coreset.py) | S min-max over all repetitions and sizes: lgbm 2.497-2.532; ridge 2.239-2.257 | S min-max over all repetitions and sizes: lgbm 2.457-2.480; ridge 2.118-2.131 | PASS |
| D2 | median alpha_max: LightGBM >= 1.5, ridge <= 1.1 | median alpha_max: lgbm 2.342, ridge 1.027 | median alpha_max: lgbm 2.445, ridge 1.012 | PASS |
| E1 | coreset < uniform at all 7 sizes | LightGBM train gap, coreset/uniform at 2k..200k: 1.660/1.926, 1.044/1.285, 0.749/1.008, 0.465/0.657, 0.284/0.437, 0.164/0.272, 0.066/0.146 | LightGBM train gap, coreset/uniform at 2k..200k: 1.826/2.099, 1.229/1.448, 0.924/1.145, 0.576/0.796, 0.373/0.557, 0.227/0.369, 0.114/0.218 | PASS |
| E2 | coreset < uniform at all 7 sizes | LightGBM prediction distance, coreset/uniform at 2k..200k: 0.0096/0.0100, 0.0073/0.0080, 0.0066/0.0070, 0.0057/0.0058, 0.0050/0.0054, 0.0049/0.0050, 0.0044/0.0045 | LightGBM prediction distance, coreset/uniform at 2k..200k: 0.0100/0.0104, 0.0077/0.0084, 0.0071/0.0076, 0.0058/0.0063, 0.0049/0.0056, 0.0046/0.0052, 0.0040/0.0044 | PASS |
| E3 (headline) | 8 slopes (2 models x 2 methods x Plots 3, 5) all < 0 | slopes: lgbm sensitivity train_gap -0.66; lgbm sensitivity test_pred_l2 -0.16; lgbm uniform train_gap -0.54; lgbm uniform test_pred_l2 -0.17; ridge sensitivity train_gap -1.13; ridge sensitivity param_l2 -0.52; ridge uniform train_gap -1.12; ridge uniform param_l2 -0.50 | slopes: lgbm sensitivity train_gap -0.59; lgbm sensitivity test_pred_l2 -0.19; lgbm uniform train_gap -0.48; lgbm uniform test_pred_l2 -0.18; ridge sensitivity train_gap -0.78; ridge sensitivity param_l2 -0.52; ridge uniform train_gap -0.99; ridge uniform param_l2 -0.50 | PASS |
| E4 | coreset slope < uniform slope | LightGBM Plot 3 slope coreset -0.66, uniform -0.54 | LightGBM Plot 3 slope coreset -0.59, uniform -0.48 | PASS |
| E5 | ridge coreset slope ratio Plot5/Plot3 in [0.25, 0.75] | ridge Plot5/Plot3 slope ratio (coreset) 0.46 | ridge Plot5/Plot3 slope ratio (coreset) 0.66 | PASS |
| E6 | LightGBM ratio < ridge ratio | slope ratio Plot5/Plot3 (coreset): LightGBM 0.24, ridge 0.46 | slope ratio Plot5/Plot3 (coreset): LightGBM 0.33, ridge 0.66 | PASS |
| E7 | ridge train gap, coreset < uniform at 2k | ridge train gap at 2k: coreset 0.1035 vs uniform 0.2708 | ridge train gap at 2k: coreset 0.0304 vs uniform 0.0839 | PASS |
| F1 (headline) | LightGBM coreset speed-up at 50k in (1.0, 10.0) | LightGBM coreset speed-up at 50k incl. build 4.24x (full fit 64.1 s) | LightGBM coreset speed-up at 50k incl. build 2.75x (full fit 59.7 s) | PASS |
| F2 | LightGBM uniform speed-up > coreset speed-up at 2k-100k | uniform/coreset speed-up at 2k..100k: 47.65/7.29, 17.69/6.25, 13.66/4.99, 10.37/4.71, 8.29/4.24, 6.53/3.66 | uniform/coreset speed-up at 2k..100k: 34.37/5.07, 13.22/3.87, 8.09/3.25, 6.28/3.05, 5.18/2.75, 4.39/2.45 | PASS |
| F3 | LightGBM coreset speed-up > 1 at 10k, 25k, 50k, 100k, 200k | LightGBM coreset speed-up at 10k..200k: 4.99, 4.71, 4.24, 3.66, 2.10 | LightGBM coreset speed-up at 10k..200k: 3.25, 3.05, 2.75, 2.45, 1.85 | PASS |

Headline criteria: A1, A2, A6, C1, D1, E3, F1. By the pre-registered decision rule, A1 and A2 failing means: *the claim "the
sensitivity coreset beats uniform sampling" is not replicated on this window.* It held at 5k, 10k, 100k and 200k rows and
did not hold at 25k and 50k (and the 2k tie matches the report's own "ties or loses").

## Key numbers next to fold 4

**LightGBM, test RMSLE, median of 5 repetitions** (full model: fold 4 0.1022, replication 0.0932)

| m | uniform (F4 / rep) | hub-strat. (F4 / rep) | coreset (F4 / rep) | coreset - uniform, F4 | coreset - uniform, rep | pairs coreset lower (rep) | perm. p (rep) |
|---|---|---|---|---|---|---|---|
| 2k | 0.1297 / 0.1150 | 0.1322 / 0.1166 | 0.1318 / 0.1154 | +0.0021 | +0.0004 | 0.40 | 0.710 |
| 5k | 0.1218 / 0.1071 | 0.1221 / 0.1060 | 0.1195 / 0.1045 | -0.0024 | -0.0026 | 0.84 | 0.040 |
| 10k | 0.1187 / 0.1023 | 0.1203 / 0.0996 | 0.1170 / 0.1006 | -0.0017 | -0.0018 | 0.68 | 0.179 |
| 25k | 0.1133 / 0.0998 | 0.1131 / 0.0986 | 0.1108 / 0.1003 | -0.0024 | +0.0005 | 0.48 | 0.468 |
| 50k | 0.1102 / 0.0976 | 0.1117 / 0.0986 | 0.1070 / 0.0984 | -0.0032 | +0.0008 | 0.52 | 0.425 |
| 100k | 0.1099 / 0.0967 | 0.1087 / 0.0950 | 0.1058 / 0.0955 | -0.0041 | -0.0011 | 0.52 | 0.452 |
| 200k | 0.1055 / 0.0971 | 0.1054 / 0.0976 | 0.1045 / 0.0942 | -0.0010 | -0.0030 | 0.76 | 0.107 |

**Ridge, test RMSLE, median of 5 repetitions** (full model: fold 4 0.1592, replication 0.1493)

| m | uniform (F4 / rep) | hub-strat. (F4 / rep) | coreset (F4 / rep) | coreset - uniform, F4 | coreset - uniform, rep | pairs coreset lower (rep) | perm. p (rep) |
|---|---|---|---|---|---|---|---|
| 2k | 0.1663 / 0.1843 | 0.1634 / 0.2554 | 0.1608 / 0.2133 | -0.0055 | +0.0290 | 0.20 | 0.944 |
| 5k | 0.1615 / 0.1725 | 0.1602 / 0.1677 | 0.1611 / 0.1619 | -0.0003 | -0.0106 | 0.88 | 0.044 |
| 10k | 0.1613 / 0.1791 | 0.1628 / 0.1456 | 0.1607 / 0.1419 | -0.0006 | -0.0371 | 0.96 | 0.008 |
| 25k | 0.1620 / 0.1470 | 0.1607 / 0.1484 | 0.1611 / 0.1457 | -0.0009 | -0.0013 | 0.40 | 0.802 |
| 50k | 0.1605 / 0.1555 | 0.1593 / 0.1434 | 0.1592 / 0.1490 | -0.0013 | -0.0066 | 0.60 | 0.401 |
| 100k | 0.1595 / 0.1645 | 0.1585 / 0.1400 | 0.1595 / 0.1428 | -0.0000 | -0.0217 | 0.76 | 0.067 |
| 200k | 0.1593 / 0.1456 | 0.1592 / 0.1599 | 0.1599 / 0.1513 | +0.0006 | +0.0057 | 0.28 | 0.810 |

"Pairs coreset lower" is the share of the 25 (coreset repetition, uniform repetition) pairs in which the coreset has the lower RMSLE; the
permutation p-value is exact, one-sided, 5 versus 5 repetitions and **not corrected for seven sizes**. Both are descriptive.

**Columns (LightGBM, 200,000 uniform rows, importance-chosen versus random columns), median of 5**

| k | importance (F4 / rep) | random (F4 / rep) |
|---|---|---|
| 10 | 0.1324 / 0.1017 | 0.2316 / 0.1949 |
| 20 | 0.1204 / 0.0976 | 0.1658 / 0.1949 |
| 40 | 0.1102 / 0.0950 | 0.1770 / 0.1285 |
| 80 | 0.1087 / 0.0949 | 0.1248 / 0.1273 |
| 160 | 0.1058 / 0.0926 | 0.1129 / 0.1035 |

**LightGBM speed-up, T_full / (T_build + T_train)** (full fit 59.7 s in fold 4, 64.1 s in the replication)

| m | coreset (F4 / rep) | uniform (F4 / rep) |
|---|---|---|
| 2k | 5.07x / 7.29x | 34.37x / 47.65x |
| 5k | 3.87x / 6.25x | 13.22x / 17.69x |
| 10k | 3.25x / 4.99x | 8.09x / 13.66x |
| 25k | 3.05x / 4.71x | 6.28x / 10.37x |
| 50k | 2.75x / 4.24x | 5.18x / 8.29x |
| 100k | 2.45x / 3.66x | 4.39x / 6.53x |
| 200k | 1.85x / 2.10x | 1.63x / 3.08x |

**Sensitivities and slopes.** Total sensitivity S, over all repetitions and sizes: LightGBM 2.497-2.532 (fold 4: 2.457-2.480), ridge
2.239-2.257 (2.118-2.131); both inside [2, 6]. Median alpha_max: LightGBM 2.34 (2.45), ridge 1.03 (1.01). Log-log slopes (coreset /
uniform): LightGBM Plot 3 -0.66 / -0.54 (fold 4: -0.59 / -0.48), Plot 5 -0.16 / -0.17 (-0.19 / -0.18), ratio Plot 5 / Plot 3 for the
coreset 0.24 (0.33); ridge Plot 3 -1.13 / -1.12 (-0.78 / -0.99), Plot 5 -0.52 / -0.50 (-0.52 / -0.50), ratio 0.46 (0.66). The sensitivity
tail reaches 287 times the uniform share 1/n (the report says about 250); the top 1% of rows hold 12.1% of the sampling mass
(`sensitivity_summary.csv`, `trackA_rep_sensitivity_hist`).

## Reading

**What replicated.** (1) The structure of the coreset: S in [2, 6], the coreset's training-loss gap (Plot 3) and its distance to the
full model's predictions (Plot 5) are lower than uniform at every one of the seven sizes, all slopes are negative, and the ratio of the
Plot 5 and Plot 3 slopes is below ridge's for trees and close to the predicted one half for ridge (0.46). (2) The column result is
at least as strong as in fold 4: importance-chosen columns beat random ones at every k, by larger margins than in fold 4, and 160 of them match
the full model (0.0926 against 0.0932). (3) The cost picture: a 50k coreset is faster than the full fit including its build (4.2x here, 2.75x in fold 4), uniform is faster
still at every size (at 200k 3.08x against 2.10x; in fold 4 the coreset was the faster one there), and for ridge the build costs
almost five times the full fit (20.2 s against 4.2 s). (4) The tree model is 37.6% lower in RMSLE than
ridge (36% in fold 4). (5) A 50k coreset sits 5.6% above the full model (4.8% in fold 4).

**What did not replicate.** (1) *Coreset beats uniform at every mid size.* In fold 4 the median difference at 5k-100k was -0.0017 to
-0.0041 (mean -0.0028); here it is -0.0026, -0.0018, +0.0005, +0.0008, -0.0011 (mean -0.0008). At 50k, the size the report
recommends, the coreset is not better than uniform in this window (median +0.0008, mean difference -0.0003, 13 of 25 pairs favour the
coreset). The min-max bands overlap at every size, and only 5k reaches an uncorrected permutation p below 0.05 (0.040). At 5k, 10k and 200k the
replication's difference is as large as fold 4's or larger (-0.0026, -0.0018, -0.0030 against -0.0024, -0.0017, -0.0010); at 25k and 50k
it has the opposite sign, and at 100k it is a quarter of the size (-0.0011 against -0.0041). The honest summary is: **the coreset helped at 5k-10k and at 200k rows, and made no detectable difference at 25k-100k**;
the "-0.0032 at 50k" is not a stable number. In fold 4 the evidence was strongest at 50k and 100k (uncorrected
permutation p 0.008 and 0.004); those are the sizes at which the replication shows nothing (p 0.42 and 0.45).
(2) *Uniform needs 100k-200k rows to match the 50k coreset.* Here uniform at 50k (0.0976) already matches the coreset at 50k (0.0984), and
uniform at 100k (0.0967) beats it. (3) *For ridge sampling barely matters.* Here the ridge medians range 0.1400 to 0.2554 against a full-data
0.1493, with min-max bands up to about 0.48 at 2k rows. Ridge was tuned to lambda = 0.0001 on the replication's holdout, so it is almost
unregularised on 328 strongly collinear columns and passes sampling noise straight through; the main run's lambda was 0.1. Several ridge
summaries beat the full ridge model (coreset at 10k: 0.1419, hub-stratified at 100k: 0.1400), which says the full ridge over-fits or does not
carry over to this season, not that sampling is better. The coreset does win the ridge training-gap comparison at small sizes (E7), but
its held-out RMSLE is not consistently better than uniform for ridge (better at 5k, 10k, 25k, 50k, 100k; worse at 2k and 200k).

**What we did not test, and should not claim.** Why the coreset's mid-size advantage shrank is not established: candidates are the
smaller and older training set (21 origins, 820k rows, no labels after June 2014), the different season and promotion mix, the 935-hub
test set, or plain noise in a 5-repetition median. This design cannot separate them, and one window cannot say whether fold 4 or the
replication is the more typical. What the pair of windows does support is that **the report's mid-size coreset advantage is
window-dependent, and its fold-4 size (-0.0032 at 50k) should not be quoted as a general result.** Suggested wording for whoever edits the
report: the coreset improves the fit to the full model (Plots 3 and 5) at every size and the test RMSLE at some sizes, and its
advantage over uniform in held-out RMSLE did not replicate at 25k-100k rows on an untouched window.

## Incident: ridge stage, one deviation from the pre-registered procedure

The first scored run finished the LightGBM stage (106 rows) and then wrote NaN for every ridge row and crashed in `sample_coreset`
("probabilities contain NaN"). Cause: in the replication's training set two columns, `Orders_TargetLag728D` and `Sessions_TargetLag728D`,
are entirely missing (a 728-day lag points before the start of the data for every origin up to June 2014), so ridge's standardisation
(median fill, divide by std) produced NaN columns. LightGBM handles missing values natively and was not affected. The
holdout score in `tune()` was NaN for every lambda, so the `min` over the grid silently kept the default 1.0: that value was an artefact, not
a tuned choice. The fix (commit `181cf49`): `ridge_scaling()` gives an all-missing column median 0 and scale 1 (columns with any value are
scaled exactly as before, so the main run is unchanged: a unit test checks the old formula on data without such columns, and the
default-path check below reproduces main-run rows, 40 of 44 identically); `tune_ridge()` now raises on a non-finite holdout score. I then removed
all 15 ridge rows from `results.csv`, set `lam` to null in `tuned.json`, and resumed with the same seeds: the runner kept the finished LightGBM
rows, re-chose ridge lambda on the same holdout (0.0001, the smallest value of the grid, so the optimum may lie below the grid; the grid is the
main run's and was not widened) and ran the ridge and column stages. The LightGBM rows were scored before this fix and I had not looked at
any LightGBM score when I made it. The invalid rows and the old `tuned.json` are kept in `ridge_nan_incident_invalid_rows.csv` and
`ridge_nan_incident_tuned_before_fix.json`. No criterion, tolerance or setting was changed.

## Default-path check (the main run is reproduced without the new flags)

After the ridge fix I re-ran the main run's configuration with no new flags (`endterm_exp.py <proj_root> <out> --stage rows --reps 1`: fold 4, seed
20261125, all seven sizes, LightGBM and ridge, repetition 0; 44 rows) and compared every row with `results/endterm_run1_results.csv`.
`tune()` returns the report's values (1,184 rounds, lambda 0.1); P = 1,133,640 and 46,830 test rows; `opt`, S, alpha_max and ridge's
`param_l2` are identical to the last digit; **40 of the 44 rows have the same test RMSLE to 6 decimals**. The other four are
LightGBM sensitivity-coreset fits (2k, 10k, 25k, 50k rows) and differ by 0.00005-0.00065 in test RMSLE (0.5% at most). That is
LightGBM's own run-to-run non-determinism on weighted fits, not a code difference: refitting one and the same coreset with the
same seed and 16 threads gave test predictions that differ by up to 0.0015 (2k) and 0.039 (10k) on single rows, while unweighted fits repeated
bit for bit (0.0 difference; also `docs/REPRODUCIBILITY.md`, "a retrain is not bit-identical"). The weighted fits therefore carry a small
noise of their own, about the size of the +0.0005 and +0.0008 coreset-minus-uniform differences at 25k and 50k in the replication.
The check ran in a scratch folder, not in the repository.

## Limitations

* **Shorter and older training data.** 21 origins and 820,474 rows (main run: 29 and 1,133,640); training labels end 18 May 2014 and the
  holdout's on 29 Jun 2014, 96 days before the test origin (main run: 0 days). The test season, October-November, appears once in training (2013).
* **About 180 hubs are missing in late 2014** (a known gap in the source data): 935 of 1,115 hubs are scored, none imputed, and the
  ridge/LightGBM training set still contains all 1,115 hubs.
* **Seen as history, never as an evaluation target.** The window was read as training or history data by the development models (the features
  of folds 1-4 and the TabPFN-TS contexts include October-November 2014 sales; the ledger's "summer-2014 incomplete origins" experiment used
  origins from the gap period, which I did not check label by label), but no Track A decision, round count, lambda, sensitivity or column choice
  was scored on it. One validation window of the earlier design study behind R1 (Track B) covers its first 32 days (`disjointness_evidence.csv`);
  that study chose nothing in Track A, but **this window must not be used to score B50**.
* **One window, five repetitions, one data source and pipeline.** This is a retrospective replication, not an independent test on fresh data,
  and a single new window cannot say which of the two windows is typical.
* **Timings** come from a shared server (load average 29-41) and cover a different row count, so the speed-up of 4.2x against 2.75x is not a
  like-for-like improvement.
* **Ridge** was run with a lambda at the edge of the grid (see above).
* **Weighted LightGBM fits are not bit-reproducible** at 16 threads (see the default-path check), so every coreset row carries a small
  run-to-run noise on top of the repetition spread; the numbers here are one execution, as in the main run.

## Noticed, not changed

Two descriptions in `report/main.tex` differ from the code that produced both windows' numbers: the report says uniform sampling is "with
replacement, weight n/m" (the code draws without replacement and unweighted, `coreset.uniform_indices`) and hub-stratified sampling takes "equal
rows per hub" (the code allocates proportionally to hub size with at least one row per hub, `coreset.hub_stratified_indices`). The comparison above
uses the code as it is, as the main run did. Also, the seed derivation gives row repetition 4 and column repetition 0 the same integer seed
(`SEED0 + 5000`) in both runs; they feed different draws.

## Files

`results/trackA_replication_2014autumn/`: `results.csv` (262 rows), `speedup.csv`, `slopes_and_S.txt`, `sensitivity_summary.csv`,
`comparison_vs_fold4.csv` (main run and replication side by side, 430 rows), `criteria_results.csv`, `secondary_stats_coreset_vs_uniform.csv`,
`disjointness_evidence.csv`, `fold6_build_info.json`, `tuned.json`, `run_meta.json`, `ridge_nan_incident_*`. Figures: `figures/trackA_rep_plot1`
(rows), `_plot1_columns`, `_plot2` (time), `_plot3`, `_plot4`, `_plot5` (each LightGBM | ridge), `_sensitivity_hist`,
`_vs_fold4_coreset_minus_uniform` (png and pdf). Code: `code/endterm/replication.py`, `build_replication_fold.py`, `replication_report.py`,
`test_replication_split.py`; `endterm_exp.py --fold 6 --seed0 20261209 --fold-dir <folder>` reproduces the run.

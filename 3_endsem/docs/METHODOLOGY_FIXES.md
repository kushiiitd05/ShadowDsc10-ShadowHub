# Methodology fixes, 6-9 Dec 2026: change log

Two methodology problems were found after the 4 Dec package. This file says what was claimed before, why it was wrong or
unsupported, what we changed, and what is still open. Nothing in `final/`, `final_b50/`, `artifacts/` or the existing files in
`results/` was changed; the replication added a new folder, `results/trackA_replication_2014autumn/`. `MANIFEST.sha256` was
regenerated after the Track A replication was merged and the report, slides and notebooks were updated (final verdicts are at the
end of this file).

| Issue | One line | Fix |
|---|---|---|
| 2 | B50 was our planned final model, but R1's design was partly chosen on sales from the forecast window and the development folds | **The audited blend is the final model.** B50 and R1 stay as labelled exploratory research |
| 1 | Track A's test window (fold 4) was called a test set, but it was also a development fold | Relabelled **retrospective test window**; the existing fold-4 re-check is cited; the whole experiment was **replicated on an untouched window, and it partly replicates**; the report's Track A claims were revised to match, and three descriptions that did not match the code were corrected |

---

## Issue 2: B50 demoted to exploratory research

### Root cause
- R1 (six LightGBM models with 135 features and six embedding networks) takes its architecture and feature recipe from an outside
  study of the public source data.
- That study scored feature comparisons on **20 Jun-31 Jul 2015, which is the forecast window**, and used validation windows that
  overlap development fold 4 and other development folds (`B50_PROVENANCE.md`, "The limitation").
- We disclosed this on 30 Nov, but kept B50 as the final model and quoted its gain (5.3%) as the headline. Retraining R1 on the
  project files, as the rebuild did, cannot remove design selection: the choices are already inside the recipe. Our leakage tests
  check what a model reads, so they cannot detect it.
- So B50's development gain is **not independently validated**, and B50 cannot stand as the final model.
- The audited blend does not have this problem. It was frozen on 26 Nov 2026, two days before the outside study began, and its
  decisions are documented in `results/experiment_ledger.md` and `FREEZE_AUDIT.md` using only the project's folds. It has its own,
  already stated, selection effects (best of about 125 variants on the same folds).

### Previous and corrected protocol

| Item | Previous (4 Dec) | Corrected (9 Dec) |
|---|---|---|
| Final model | B50 = 50/50 log blend of the audited blend and R1 | **The audited blend:** `hp17` x 3 seeds, 0.8 / 0.2 log blend with TabPFN-TS (365/730 mix) |
| Official forecast, 20 Jun-31 Jul 2015 | `final_b50/submission_b50.csv` | **`final/submission_final.csv`** (SHA-256 `7d44a050...4484`, frozen 26 Nov) |
| Headline development RMSLE, folds 1-4 | 0.1060 (B50), "5.3% lower" than the audited blend | **0.1129 as frozen**; 0.1119 production-way rescore |
| Role of B50 and R1 | The submitted model | Exploratory research, shown only in labelled places |
| Label used for B50 | "gains may be optimistic" | "Design partly chosen using public sales from the forecast window and development folds; not independently validated; not the submitted model" |
| 5.3% (and 6.3%) | Presented as the improvement | **Not presented as an improvement**; kept as a record in exploratory sections |
| Slide 9 | B50 equation, table with B50 | The audited blend; B50 only on backup slide B2 |
| Frozen evidence | unchanged | unchanged (no file in `final/`, `final_b50/`, `artifacts/`, `results/` was touched) |

### The two audited-blend numbers
- **0.1129** is the mean RMSLE on folds 1-4 (all rows) of the blend as frozen. Its trees were trained without the last six weeks of
  origins (the early-stopping holdout was purged even with fixed rounds). It is the number the freeze gate used, so it is the
  primary figure.
- **0.1119** is the production-way rescore: the same recipe retrained on every origin, as `final/` and R1 are
  (`protocol_check/prodprotocol_mean_f1-4.csv`). It is always labelled as a rescore.
- For scale: the like-for-like `cs02` baseline is 0.1170, and the earlier three-model blend 0.1250.

### Previous and corrected headline results

| Quantity | Previous | Corrected |
|---|---|---|
| Headline model | B50 | Audited blend |
| Mean RMSLE folds 1-4 | 0.1060 (B50) vs 0.1119 (audited), 5.3% | **0.1129 as frozen** / 0.1119 production-way rescore (audited blend) |
| 9 May-19 Jun (fold 4), all rows | audited 0.0974, B50 0.0942 | **audited blend 0.0999 as frozen**, 0.0974 production-way. B50 0.0942 only in exploratory sections |
| First scoring (30 Nov) | 0.1129 -> 0.1057, 6.3% | kept as history only; compared two training protocols |
| Gain over the like-for-like `cs02` baseline | not the headline | +0.0045 on folds 2-4 (gate 0.0024), every seed 0.0046-0.0047, also without fold 4 |
| Track A numbers | 0.1022, 0.1070, 0.1102, 2.75x | **unchanged** |

The fold-4 frozen value is 0.099851 (`results/b50_fold_scores.csv`, column `audited`, 0.09985), which rounds to 0.0999.
`FREEZE_AUDIT.md` prints 0.0998 for the same quantity; this is a rounding difference, not a different number.

### What changed in each file

| File | Change |
|---|---|
| `README.md`, `docs/INDEX.md`, `3_endsem/README.md` | Final model = audited blend, with the pointer to `final/submission_final.csv`; B50 and R1 in exploratory rows and sections; limits updated |
| `docs/B50_PROVENANCE.md` | Dated status-change section at the top (6-9 Dec 2026); original 30 Nov text kept below it |
| `docs/MODEL_EVIDENCE.md` | Rewritten around the audited blend (including the exact blend identity for 0.8/0.2, fold 2: 0.0139870 - 0.0009699 = 0.0130171, RMSLE 0.1141); the B50 comparison is the last, labelled exploratory section |
| `docs/PRESENTATION_BRIEF.md` | Section 0, slide 9, backup slides, question sheet and "do not say" list rewritten; Track A window relabelled |
| `docs/FINAL_CHECKLIST.md`, `docs/TEAM_HANDOVER.md` | Status, model paragraph, "changed since" table, tasks and teammate message updated |
| `docs/RESEARCH_REPORT.md`, `docs/REPRODUCIBILITY.md`, `docs/FREEZE_AUDIT.md` | Final-model wording; B50 labelled exploratory; FREEZE_AUDIT gets status notes and section 8 is marked reversed |
| `protocol_check/README.md` | Banner: exploratory; 0.1119 is the final model's rescore |
| `report/main.tex` | Abstract, readout, reading guide, Section 1 box, Section 6 (now "The final forecaster: the audited blend"), Sections 7-10, limitations and conclusion; after the replication also Sections 3-5 (methods, Plot 1 caption, reading, trade-off, ridge), a replication subsection with one table and a limits box, Q&A, limitations and conclusion |
| `report/b50_overview.tex` | Now Appendix A: "Exploratory research: B50 and R1 (not the submitted model)" |
| `report/main.pdf` | Rebuilt twice with `pdflatex` (11 pages, the same count as before) |
| `code/make_figures.py` | Pipeline, ladder and forecast-example figures mark the audited blend as final and B50 as exploratory; figures can be drawn one at a time (`python code/make_figures.py fig_pipeline`) |
| `figures/fig_pipeline.*`, `fig_model_ladder.*`, `fig_forecast_examples.*` | Regenerated. No Track A figure was touched |
| `slides/build_deck.js`, `.pptx`, `.pdf` | Slide 9 is the audited blend; B2 is B50, labelled exploratory; slide 1, 8 and B1 text relabelled. After the replication: a replication line on slides 2-8, slide 3 and 8 titles no longer claim the coreset beats uniform in general, new backup slide B4 |
| `code/build_notebook.py`, `notebook/*.ipynb` | Text updated; notebook 1 gets section 6b (replication criteria and the coreset-minus-uniform comparison); all three notebooks re-executed with no errors |
| `code/b50_audit.py`, `code/model/predict_b50.py`, `code/model/b50/package_b50.py` | Docstrings only: B50 is exploratory. No behaviour change |

### Verdict
B50 is removed from the primary results. The submitted model is the audited blend, whose design used only the project's folds.
This is not a finding that B50 is worse. It is a finding that B50's advantage **cannot be validated** with the data we have,
because the sales that helped design R1 are the sales we would score it on. We cannot say whether B50 would have won on data that
played no part in R1's design.

---

## Issue 1: Track A's test window is a retrospective test window

### Root cause
Track A's test window, 9 May-19 Jun 2015 (46,830 rows), is also development fold 4. Fold-4 scores were part of earlier decisions,
for example `cs02` over `base` and the forecaster's gate and weight. Calling it an untouched or independent "test set" overstated
what it can show.

### Relabel
- Where docs, report, slides and notebooks said "test set" or "end-term test window" for this window, they now say
  **retrospective test window**: fold 4, earlier a development fold.
- The standard sentence: every decision that used fold 4 was re-taken without it and none changed (ledger section E,
  `results/leakage_check_without_fold4.csv`); Track A's rounds, ridge lambda, sensitivities and column choice used training-only data.
- Track A compares sampling methods under one fixed model (`cs02`, and ridge). The absolute 0.1022 is still a development-fold
  number. The relabel alone does not make the comparison independent, so the experiment was replicated (below).

### The existing fold-4 re-check (`results/leakage_check_without_fold4.csv`)

| Decision | With fold 4 | Without fold 4 | Same? |
|---|---|---|---|
| `cs02` over `base` (folds 2-4 / 2-3) | adopt, +0.0093 | adopt, +0.0119 (fold 1 +0.0210) | yes |
| `hp17` alone, gate | fails, +0.0019 | fails, +0.0025 (seed 08 loses fold 2) | yes |
| `hp17` + TabPFN-TS mix, w 0.2, gate | passes, +0.0045 | passes, +0.0050, every seed positive | yes |
| TabPFN-TS weight | 0.2 kept (0.3: +0.0007) | 0.2 kept (0.3: +0.0006) | yes |
| 365/730 context mix | kept (730: +0.0008) | kept (730: +0.0010) | yes |
| Rounds (1184), ridge lambda, learning rate 0.05, sensitivities, column choice | fold 4 not used | n/a | yes |

This check covers Track A and the audited blend. It does not cover R1's design history.

### Track A replication on an untouched window (9 Dec 2026): partly replicates

**Protocol.** Plan and 24 pass/fail criteria committed before any replication score was computed
(`TRACKA_REPLICATION_PREREG.md`, commit `5679072`); results in `TRACKA_REPLICATION_RESULTS.md` and
`results/trackA_replication_2014autumn/` (`criteria_results.csv`, `comparison_vs_fold4.csv`, `secondary_stats_coreset_vs_uniform.csv`,
`disjointness_evidence.csv`, `tuned.json`); figures `figures/trackA_rep_*`. Same code path, models, methods, sizes (2k-200k), loss and
5 repeats as the main run; new window and seed.

| | Main run (fold 4) | Replication |
|---|---|---|
| Test labels | 9 May-19 Jun 2015 | 4 Oct-14 Nov 2014 (origin 2014-10-03) |
| Test rows (hubs) | 46,830 (1,115) | 39,270 (935) |
| Training rows (origins) | 1,133,640 (29) | 820,474 (21) |
| LightGBM rounds / ridge lambda (tuned on a training-only holdout) | 1,184 / 0.1 | 844 / 0.0001 (grid edge) |
| Seed | 20261125 | 20261209 |
| Full model test RMSLE, LightGBM / ridge | 0.1022 / 0.1592 | 0.0932 / 0.1493 |

**Disjointness.** The replication test window overlaps by 0 days with every development fold's labels, every tuning holdout
(including Track A's main-run holdout) and the fold-5 window; the closest is 49 days to fold 1's origin and 65 days after fold 5's
labels (`disjointness_evidence.csv`, asserted in `test_replication_split.py`). One overlap is on record: the earlier R1 design study (a
Track B component) used a validation window (18 Sep-4 Nov 2014) that covers the first 32 days of the replication window. That study
chose nothing in Track A, so the replication is clean for Track A, but **this window must not be used to score B50**.

**Result: 20 of 24 pre-registered criteria pass; 5 of 7 headline criteria pass.**

| Criterion | Pre-registered rule | Replication | Fold 4 | Result |
|---|---|---|---|---|
| A1 (headline) | coreset < uniform at 50k | +0.0008 (0.0984 vs 0.0976) | -0.0032 | **FAIL** |
| A2 (headline) | coreset < uniform at 5k, 10k, 25k, 50k, 100k | -0.0026, -0.0018, +0.0005, +0.0008, -0.0011 | -0.0024, -0.0017, -0.0024, -0.0032, -0.0041 | **FAIL** |
| A3 | coreset < uniform at 200k | -0.0030 | -0.0010 | pass |
| A6 (headline) | 50k coreset within 10% of the full model | +5.6% | +4.8% | pass |
| A7 | uniform at 100k >= coreset at 50k | uniform 0.0967 beats coreset 0.0984 | opposite (0.1099 vs 0.1070) | **FAIL** |
| B1 | ridge medians within 0.005 of the full ridge model | largest gap 0.0297 | 0.0037 | **FAIL** |
| C1 (headline) | importance columns beat random at every k | yes, every k | yes | pass |
| D1 (headline) | 2 <= S <= 6 | LightGBM 2.50-2.53, ridge 2.24-2.26 | 2.46-2.48, 2.12-2.13 | pass |
| E1, E2 | coreset better on Plots 3 and 5 at all 7 sizes | yes | yes | pass |
| E3 (headline) | all 8 slopes negative | yes | yes | pass |
| F1 (headline) | coreset 50k speed-up in (1, 10) | 4.24x (full fit 64.1 s) | 2.75x | pass |
| Others (A4, A5, A8, B2, C2, D2, E4-E7, F2, F3) | see `TRACKA_REPLICATION_RESULTS.md` | all pass | | pass |

**What replicated:** the coreset's closeness to the full model (Plots 3 and 5, all seven sizes), S, all eight slopes, the column
result, the 50k cost picture, and the tree-over-ridge gap (37.6% lower; 35.8% on fold 4).
**What did not:** the coreset's test-RMSLE edge over uniform. It is below uniform at 5k, 10k, 100k and 200k, but not at 25k and 50k;
uniform at 100k beats the 50k coreset; and ridge is far more sensitive to the sampling method (medians 0.140-0.255 against 0.1493).
**Strength:** the mean coreset gain over 5k-100k is -0.0008 (fold 4: -0.0028); the min-max bands overlap at every size; only 5k reaches
an uncorrected permutation p < 0.05 (0.040). The replication cannot say which window is typical or why the edge shrank.

**Limitations.**
- One window and five repeats; a retrospective replication, not fresh data.
- Shorter and older training data (labels end 18 May 2014, the holdout's on 29 Jun 2014, 96 days before the test origin; the test season
  appears once in training).
- 935 of 1,115 hubs are scored (a gap in the source data); the full ridge model may be over-fitted or not carry over to this season.
- Ridge's lambda was tuned to 0.0001, the smallest value of the grid: a possible cause of its erratic medians, not an established one.
- Timings come from a shared server (load average 29-41) and a different row count, so 4.24x against 2.75x is not a like-for-like
  improvement.
- Weighted LightGBM refits are not bit-for-bit repeatable under multithreading: up to 0.04 on single rows and at most 0.00065 RMSLE
  on aggregates (the default-path check reproduced 40 of 44 main-run rows exactly). That is about the size of the +0.0005 and +0.0008
  coreset-minus-uniform gaps at 25k and 50k.
- **Seed:** row repeat 4 and column repeat 0 share one integer seed (`SEED0 + 5000`) in both runs. They are separate experiments with
  different draws, so this is harmless.
- **Ridge NaN incident.** The first scored run wrote NaN for every ridge row: two columns (`Orders_TargetLag728D`,
  `Sessions_TargetLag728D`) are entirely missing in the replication's training set, which made ridge's standardisation NaN, and the
  lambda grid silently kept the default 1.0. The fix (`181cf49`) gives an all-missing column median 0 and scale 1, and `tune_ridge()`
  now raises on a non-finite holdout score. The main run is unchanged (checked on its configuration), the LightGBM rows had been scored
  before the fix and none had been looked at, the invalid rows are kept in `ridge_nan_incident_invalid_rows.csv`, and no criterion,
  tolerance or setting was changed.

### Corrections to the report's description of Track A (found while checking the report against the code)
The code (`code/endterm/coreset.py`, `endterm_exp.py`) is what produced both windows' numbers. The report described three things
differently; the text was corrected, the code was not changed.

| Item | Report said | Code does | Corrected in |
|---|---|---|---|
| Uniform sampling | `m` rows with replacement, weight `n/m` | `m` rows **without** replacement, **unweighted** (`uniform_indices`) | report section 3 |
| Hub-stratified sampling | equal rows per hub | **proportional** allocation by hub, at least one row per hub, unweighted (`hub_stratified_indices`) | report section 3 |
| Rough-model sample size | 20k rows | `max(10,000, n/50)` rows: **22,672** for fold 4 (16,409 for the replication). The column-importance rough model does use 20,000 rows | report sections 4-5, slides 5, brief |

Also made explicit: the coreset draws `m` rows **with** replacement with probability `p_i = s_i/S` and weight `1/(m p_i)` (as
reported), the fits rescale weights to mean 1, and the sensitivity denominator is the plain sum over the training rows (the report
wrote `sum_j w_j f_j`; the weights are 1 on the full training set). The end-term guidelines themselves are not in the repository (only
the midterm guidelines), so these formulas were checked against the code, not against the course text.

### Previous and corrected Track A claims

| Previous claim (report, slides, docs) | Corrected |
|---|---|
| The 50k coreset "beats uniform sampling at every mid size" (abstract, Plot 1 caption) | On fold 4 it is below uniform from 5k to 200k; on the replication it is not at 25k and 50k. The edge is small and window-dependent |
| "-0.0032 at 50k" quoted as the result | Fold-4 value only; +0.0008 on the replication. Not quoted as general |
| "Uniform needs 100k-200k rows to match the 50k coreset" | Fold 4 only; on the replication uniform at 100k beats the 50k coreset |
| "For ridge all methods agree / sampling barely matters" | Fold 4 only (within 0.004); on the replication ridge medians span 0.140-0.255 (lambda 0.0001) |
| "Use m = 50,000 rows with the sensitivity coreset" (slide 8 title) | "A 50k coreset: +0.0048 RMSLE, 2.75x faster than the full fit"; the edge over uniform is described as mixed |
| Coreset tracks the full model better (Plots 3 and 5), S, slopes, columns, speed-up | Kept; these replicated |

## Final verdicts

- **Issue 1 (test independence): fixed by the replication.** The experiment now has an untouched-window check (0 days of overlap with
  every development window, plan committed before scoring). **The replication partly supports the original claims** (20 of 24
  criteria, 5 of 7 headline). The claims that did not replicate were revised in the report, slides, docs and notebooks to match the
  evidence, and the three code-vs-text mismatches above were corrected.
- **Issue 2 (B50): resolved.** B50 is exploratory research; the audited blend (`final/submission_final.csv`) is the final model.
- **Open item for staff:** whether TabPFN-TS (a pretrained model) is allowed by the course rules.

---

## Open items for staff and the team

1. **Is TabPFN-TS permitted?** The final model blends in TabPFN-TS, a pretrained model that reads each hub's history at prediction
   time. We have not verified that the course rules allow a pretrained model. This needs an answer from the instructor. If it is
   not allowed, the fallbacks are the `hp17` x 3 seeds forecast alone (the per-seed files `final/test_pred_lightgbm_s*.npy`; it
   fails the gate by itself) or the `cs02` recipe (`final_retrain.py --recipe cs02`).
2. **Forecast-window score.** The supplied files have no sales for 20 Jun-31 Jul 2015, so no score is reported. The public source
   data does have them. We have not used them to score anything. Earlier documents gave R1's design as the reason not to score
   there; that reason now applies only to B50. Whether to score the final model on that window is a question for staff and the
   team.
3. **Contributions and timing.** Four members still confirm their report lines; the exclusive-server timing rerun is still open
   (both unchanged from the checklist).
4. **Presenting Track A.** Presenters should say "partly replicated" (`PRESENTATION_BRIEF.md`, question sheet) and not quote the
   fold-4 gap at 50k as a general result.

## How this was checked
- Report: `pdflatex` twice, 11 pages (as before); the two remaining overfull boxes were already there (6.4 pt and 1.4 pt).
- Slides: 9 rubric slides plus a cover and backups B1-B4 (15 pages); every slide image was checked for overflow and overlap.
- Notebooks: regenerated and executed, 0 error outputs; notebook 1 section 6b reads `criteria_results.csv` (20 pass, 4 fail; 5 of 7
  headline pass); notebook 2 reproduces `final/submission_final.csv` (asserted, max log difference below 1e-9) and notebook 3
  reproduces the exploratory B50 file.
- Tests: `python -m pytest -q 3_endsem/code` with `SHADOWHUB_PROJ` and `TRACKA_REP_FOLDS` set gave 146 passed; without them 139 passed
  and 7 skipped.
- Frozen folders: `git diff` against the pre-fix commit `d14030f` shows no change under `final/`, `final_b50/`, `artifacts/` or the
  existing `results/` files.
- `MANIFEST.sha256`: regenerated with the command in `TEAM_HANDOVER.md` section 5 (278 files) and verified with `sha256sum -c`.

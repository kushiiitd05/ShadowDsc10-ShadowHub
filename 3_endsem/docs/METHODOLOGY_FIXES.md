# Methodology fixes, 6-9 Dec 2026: change log

Two methodology problems were found after the 4 Dec package. This file says what was claimed before, why it was wrong or
unsupported, what we changed, and what is still open. Nothing in `final/`, `final_b50/`, `artifacts/` or the existing files in
`results/` was changed. `MANIFEST.sha256` is stale on purpose: it is regenerated once, after both fix branches are merged.

| Issue | One line | Fix |
|---|---|---|
| 2 | B50 was our planned final model, but R1's design was partly chosen on sales from the forecast window and the development folds | **The audited blend is the final model.** B50 and R1 stay as labelled exploratory research |
| 1 | Track A's test window (fold 4) was called a test set, but it was also a development fold | Relabelled **retrospective test window**; the existing fold-4 re-check is cited; a replication on an autumn-2014 window is being added |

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
| `report/main.tex` | Abstract, readout, reading guide, Section 1 box, Section 6 (now "The final forecaster: the audited blend"), Sections 7-10, limitations and conclusion |
| `report/b50_overview.tex` | Now Appendix A: "Exploratory research: B50 and R1 (not the submitted model)" |
| `report/main.pdf` | Rebuilt (11 pages, the same count as before) |
| `code/make_figures.py` | Pipeline, ladder and forecast-example figures mark the audited blend as final and B50 as exploratory; figures can be drawn one at a time (`python code/make_figures.py fig_pipeline`) |
| `figures/fig_pipeline.*`, `fig_model_ladder.*`, `fig_forecast_examples.*` | Regenerated. No Track A figure was touched |
| `slides/build_deck.js`, `.pptx`, `.pdf` | Slide 9 is the audited blend; B2 is B50, labelled exploratory; slide 1, 8 and B1 text relabelled |
| `code/build_notebook.py`, `notebook/*.ipynb` | Text updated; all three notebooks re-executed with no errors |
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
- Track A compares sampling methods under one fixed model (`cs02`, and ridge), so the coreset-versus-uniform comparison is not
  affected by the overlap. The absolute 0.1022 is still a development-fold number.
- A pre-registered replication on an autumn-2014 window is being added. Until its results arrive, every file says only that it is
  being added.
- Track A numbers and figures are unchanged.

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

### Track A replication (Phase 2)

<!-- PHASE2: Track A replication results -->
*Pending.* A pre-registered replication of the Track A comparison (uniform, hub-stratified and sensitivity coreset under the same
fixed model) on an autumn-2014 window is being added. Its window, sizes, medians and verdict will replace this block.
<!-- /PHASE2 -->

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
3. **`MANIFEST.sha256`** is stale after these edits and must be regenerated once, after both branches are merged.
4. **Contributions and timing.** Four members still confirm their report lines; the exclusive-server timing rerun is still open
   (both unchanged from the checklist).
5. **Track A replication.** Phase 2 results go into the report, slides, `PRESENTATION_BRIEF.md` and the block above.

## How this was checked
- Report: `pdflatex` twice, 11 pages (as before); the two remaining overfull boxes were already there (6.4 pt and 1.4 pt).
- Slides: 9 rubric slides plus a cover and backups B1-B3 (14 pages); every slide image was checked for overflow and overlap.
- Notebooks: regenerated and executed, 0 error outputs; notebook 2 reproduces `final/submission_final.csv` (asserted, max log
  difference below 1e-9) and notebook 3 reproduces the exploratory B50 file.
- Tests: `python -m pytest -q 3_endsem/code` gave 131 passed.
- Frozen folders: `git status` shows no change under `final/`, `final_b50/`, `artifacts/` or `results/`.

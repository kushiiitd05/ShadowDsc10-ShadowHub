# CSE558 End-term, group DSC 10: coresets for 42-day hub demand, and the final forecaster (the audited blend)

Course: CSE558 Data Science, IIIT-Delhi, Monsoon 2026. Dataset: the Shadow Hub database (1,115 retail hubs, daily orders,
1 Jan 2013 to 19 Jun 2015). The raw files are in [`../1_midterm/data/raw`](../1_midterm/data/raw).

## Start here

| Want to | Open |
|---|---|
| Read the study | [`report/main.pdf`](report/main.pdf) |
| See what changed on 6-9 Dec 2026 (B50 demoted, Track A's test window relabelled) | [`docs/METHODOLOGY_FIXES.md`](docs/METHODOLOGY_FIXES.md) |
| See every table and figure rebuilt (laptop or Colab, under a minute) | [`notebook/01_endterm_results.ipynb`](notebook/01_endterm_results.ipynb) |
| Re-run the final model (the audited blend) and rebuild its forecast (about 10 s) | [`notebook/02_run_frozen_forecaster.ipynb`](notebook/02_run_frozen_forecaster.ipynb) |
| Rebuild the exploratory B50 forecast, without PyTorch (not the submitted model) | [`notebook/03_run_b50_forecaster.ipynb`](notebook/03_run_b50_forecaster.ipynb) |
| See how B50 was built, why it is exploratory, and its limits | [`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md) |
| See the like-for-like B50 vs audited-blend check (4 Dec, exploratory) | [`protocol_check/README.md`](protocol_check/README.md) |
| Build or review the slides | [`docs/PRESENTATION_BRIEF.md`](docs/PRESENTATION_BRIEF.md) (9 slides, slide by slide, with the reasoning); the deck is in `slides/` (`DSC10_endterm.pptx` and `.pdf`) |
| Explain the last slide with evidence | [`docs/MODEL_EVIDENCE.md`](docs/MODEL_EVIDENCE.md) |
| Check what is finished and what the team still needs to do | [`docs/FINAL_CHECKLIST.md`](docs/FINAL_CHECKLIST.md) |
| Take over the remaining work | [`docs/TEAM_HANDOVER.md`](docs/TEAM_HANDOVER.md) |

All three notebooks start with a setup cell. When they are opened outside the repository (for example on Colab), it clones the
repository with a sparse checkout of `3_endsem/` and the raw data, and installs any missing package.

**The final model is the audited blend,** frozen on 26 Nov 2026 in [`final/`](final/). Its forecast for 20 Jun-31 Jul 2015 is
[`final/submission_final.csv`](final/submission_final.csv). Mean development RMSLE on folds 1-4 is **0.1129 as frozen**, and 0.1119
when its trees are retrained on every origin (the production-way rescore). We report no score for the forecast window.

**B50 and R1 are exploratory research, not the submitted model.** R1's design was partly chosen using public sales from the
forecast window and from the development folds. B50's scores are therefore not independently validated, and we do not present them
as an improvement. The code, the 12 saved R1 models and the scores stay in the repository, labelled as exploratory.
[`docs/METHODOLOGY_FIXES.md`](docs/METHODOLOGY_FIXES.md) says what changed and why.

## Two tracks and the models

| Name | What it is | Used for |
|---|---|---|
| `cs02` | LightGBM: 63 leaves, feature fraction 0.2, row bagging 0.85, min child 80, learning rate 0.05, 1184 rounds | **x\*** of the coreset study (Track A, the course rubric), with ridge as the second model |
| `hp17` | The same LightGBM, tuned: 255 leaves, feature fraction 0.15, min child 160, L2 24.1, learning rate 0.025, 1000 rounds | The trees in the audited blend |
| **Audited blend (final model, frozen 26 Nov)** | `expm1(0.8 * mean over 3 seeds of log1p(hp17) + 0.2 * log1p(TabPFN-TS))`. TabPFN-TS is the equal log mix of its 365- and 730-day contexts, 0.10 each. Closed days = 0 | **The submitted forecast: `final/submission_final.csv`** for 20 Jun-31 Jul 2015. Development scores only (Track B) |
| R1 and B50 (exploratory, not submitted) | R1 is 70% six LightGBM models and 30% six embedding networks, using the recipe from our study of the public Rossmann data. B50 is `expm1(0.5 * log1p(audited blend) + 0.5 * log1p(R1))`. **R1's design was partly chosen using public sales from the forecast window and development folds; not independently validated; not the submitted model** | `final_b50/submission_b50.csv`, kept as research. Its scores appear only in labelled exploratory sections |

The final model is not coreset-ed, and we haven't run a coreset of R1. TabPFN-TS is pretrained and reads each hub's history at
prediction time, so it has no training loss and no rows to weight. The rubric also needs the same model refitted for every summary.

## Deliverables

| File | What it is |
|---|---|
| [`report/main.pdf`](report/main.pdf) | The end-term report; the final model's equation is in section 6, and B50 is in Appendix A (exploratory). Sources: `report/main.tex` and `report/b50_overview.tex` |
| [`notebook/`](notebook/) | `01_endterm_results.ipynb` (results, gate, leakage check), `02_run_frozen_forecaster.ipynb` (the final model, the audited blend) and `03_run_b50_forecaster.ipynb` (exploratory B50), all executed |
| [`code/`](code/) | All code: end-term experiments, coreset, model training, TabPFN-TS member, final retrain, sanity checks, audit, leakage check, figures |
| [`final/`](final/) | **The final model, the audited blend:** three LightGBM boosters (gzip), their exact input matrix (`forecast_matrix_open.parquet`), the forecast file `submission_final.csv`, a manifest with SHA-256, the freeze record and the checks |
| [`docs/METHODOLOGY_FIXES.md`](docs/METHODOLOGY_FIXES.md) | Change log of the 6-9 Dec 2026 fixes: root causes, previous vs corrected protocol, results before and after, the replication verdict, open items for staff |
| [`docs/TRACKA_REPLICATION_PREREG.md`](docs/TRACKA_REPLICATION_PREREG.md), [`docs/TRACKA_REPLICATION_RESULTS.md`](docs/TRACKA_REPLICATION_RESULTS.md) | The Track A replication on an untouched window: plan committed before scoring, and every criterion's result (partly replicates) |
| [`final_b50/`](final_b50/) | Exploratory, not the submitted model: the B50 forecast, R1's 12 saved models, their inputs, and a manifest with SHA-256 |
| [`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md) | Status change (B50 is exploratory), then how B50 was built, its checks, and why its gains are not independently validated |
| [`protocol_check/`](protocol_check/) | The like-for-like rescore of B50 vs the audited blend (audited trees retrained on every origin, as R1 and the final retrain are): scores, checks, derived numbers and the logs. Source of the 0.1119 production-way rescore of the audited blend, and of the exploratory B50 figures |
| [`docs/PRESENTATION_BRIEF.md`](docs/PRESENTATION_BRIEF.md) | 7-minute, 9-slide plan: the claim, figure, notation, script and reasoning per slide, plus a question sheet |
| [`docs/TEAM_HANDOVER.md`](docs/TEAM_HANDOVER.md) | What is done, what is left, who did what, and the files to read |
| [`docs/FREEZE_AUDIT.md`](docs/FREEZE_AUDIT.md) | Seven-row freeze audit, recomputed gate table, post-freeze checks, open issues, GO/NO-GO |
| [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) | Short research report of the model-improvement work |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | How to rerun everything, at three levels of cost |
| [`results/experiment_ledger.md`](results/experiment_ledger.md) | Every idea tried, the measured result and why it failed or passed |
| `MANIFEST.sha256` | SHA-256 of every file in this folder (`shasum -a 256 -c MANIFEST.sha256`) |

## Headline results (all from `results/`)

| Quantity | Value |
|---|---|
| Full LightGBM x\*: test RMSLE / R² (log) / fit time | 0.1022 / 0.9992 / 59.7 s (ridge 0.1592 / 0.9980 / 4.3 s) |
| Coreset at m = 50,000 rows (4.4%) vs uniform, fold 4 | 0.1070 vs 0.1102 test RMSLE; 2.75x vs 5.18x end-to-end speed-up |
| Coreset vs uniform, LightGBM, fold 4 | below uniform at every size from 5k to 200k; tie at 2k |
| **Replication on an untouched window** (4 Oct-14 Nov 2014, 935 hubs; `results/trackA_replication_2014autumn/`) | **Partly replicates: 20 of 24 pre-registered criteria, 5 of 7 headline criteria.** The coreset is closer to the full model at all 7 sizes (Plots 3 and 5), S 2.50-2.53, all 8 slopes negative, columns and speed-up (4.24x at 50k) replicate. The accuracy edge over uniform does not: +0.0005 at 25k and +0.0008 at 50k (fold 4: -0.0024, -0.0032), uniform at 100k beats the 50k coreset, and ridge is erratic (lambda 0.0001). See `docs/TRACKA_REPLICATION_RESULTS.md` |
| Total sensitivity S / largest roughness alpha | 2.47 / 2.45 (LightGBM), 2.12 / 1.01 (ridge) |
| Slope ratio Plot 5 / Plot 3 | 0.66 ridge (theory about 0.5), 0.33 LightGBM (no guarantee for trees) |
| Features the trees use (split gain) | hub x weekday x promotion profile 46%, rolling order windows 22%, promotion calendar 8% |
| Fold 4 = retrospective test window (Track A) | Fold 4 was earlier a development fold. Every Track A and audited-blend decision that used it was re-taken without it: none changes (`results/leakage_check_without_fold4.csv`, ledger section E). This check does not cover R1's design history |
| **Final model (audited blend), mean RMSLE on folds 1-4, all rows** | **0.1129 as frozen** (trees trained without the last six weeks of origins, the number the freeze gate used). **0.1119** with its trees retrained on every origin, the production-way rescore (`protocol_check/prodprotocol_mean_f1-4.csv`). For scale: like-for-like `cs02` baseline 0.1170, earlier three-model blend 0.1250 |
| Final model vs like-for-like baseline | +0.0045 RMSLE on development folds 2-4 (each seed 0.0046-0.0047); passes every gate condition, also without fold 4 |

### Exploratory results (B50 and R1; not the submitted model)
R1's design was partly chosen using public sales from the forecast window and from the development folds, so none of these is an
independent result, and we do not present them as an improvement.

| Quantity | Value |
|---|---|
| B50 vs the audited blend, mean RMSLE on folds 1-4, like for like | 0.1119 -> 0.1060 (5.3% lower; 3.9% on ordinary days). R1 alone is 0.1040 (`protocol_check/prodprotocol_mean_f1-4.csv`). First scored as 0.1129 -> 0.1057 (6.3%), with audited trees trained without the last six weeks of origins (`results/b50_fold_scores.csv`) |

## Frozen protocol (fixed before scoring)
- **Metric:** RMSLE (RMSE of log1p) and R² on the log scale. Closed days are kept with prediction 0, and RMSLE without open-but-zero rows is also reported.
- **Seeds:** 20260807, 20260808, 20260809. Noise floor: 0.0012 (seed-to-seed).
- **Gate:** folds 2-4 mean gain >= 0.0024; >= 2 of 3 folds improve; same sign on all seeds; holds without open-zero rows; fold 5 checked.
- **End-term:**
  - Split: train = every origin whose 42-day label window ends on or before 27 Mar 2015; retrospective test window = 9 May-19 Jun 2015 (46,830 rows; fold 4, earlier a development fold). The origin of 27 Mar (labels 28 Mar-8 May) is a training-only holdout, used once to set x\*'s number of rounds and ridge's lambda; origins overlapping it are purged.
  - Identical model settings at every summary size.
  - 5 repeats with new seeds; medians with min-max bands; uniform on every plot.
  - Test-window rows are never used for fitting, sampling probabilities or column choice. Track A's rounds, ridge lambda, sensitivities and column choice used training-only data.
  - Track A compares sampling methods under one fixed model. It was replicated on an untouched autumn-2014 window with the same code and a new seed (pre-registration `docs/TRACKA_REPLICATION_PREREG.md`, results `docs/TRACKA_REPLICATION_RESULTS.md`); the replication only partly supports the fold-4 claims, as above.

## Run
```bash
pip install -r requirements.txt
python code/model/predict_frozen.py            # rebuild the final model, the audited blend (exact)
python code/model/predict_b50.py               # exploratory: rebuild the B50 forecast from its saved models
python code/b50_audit.py                       # exploratory: recompute the B50 development scores
python code/freeze_audit.py && python code/leakage_check.py && python code/feature_importance.py && python code/make_figures.py
python code/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebook/*.ipynb
python -m pytest -q code                        # unit tests
cd report && tectonic main.tex
```
The heavy steps (origin tables, 260 end-term fits, TabPFN-TS, final retrain) need the server; see `docs/REPRODUCIBILITY.md`.

## Folder map

| Folder | Contents |
|---|---|
| `code/endterm/` | `endterm_exp.py` (split, x\*, sampling, coreset, timing), `coreset.py`, `make_plots.py`, `test_coreset.py`; the replication: `replication.py`, `build_replication_fold.py`, `replication_report.py`, `test_replication_split.py` |
| `code/model/` | `exp_runner.py` (recipes, folds), `helpers.py`, `blend.py`, `predict_frozen.py` (re-run the final model, the audited blend), `predict_b50.py` (rebuild exploratory B50), `b50/` (R1 recipe and packaging, exploratory), `g8_final/` (final retrain, input-matrix export, sanity checks, tests), `g10_neural/` (TabPFN-TS), `g6c_blend/` (Optuna study) |
| `code/src/` | feature pipeline used for every run (origin tables, folds, forecast frame) |
| `code/` | `b50_audit.py` (exploratory), `freeze_audit.py`, `leakage_check.py`, `feature_importance.py`, `make_figures.py`, `build_notebook.py`, tests |
| `results/` | end-term results, speed-up, slopes, search tables (20 configs, 80 Optuna trials, 5 finalists, TabPFN grid), audit outputs, leakage check, feature importance, ledger; `trackA_replication_2014autumn/` (the replication) |
| `artifacts/oof/` | out-of-fold predictions: `cs02` and `hp17` (3 seeds, folds 1-5), TabPFN-TS 365 and 730 days, `base` vs `cs02` screening runs; `b50_f1-5.csv.gz` (audited blend and R1 on folds 1-5; the audited column is the final model's) |
| `artifacts/test_window/` | TabPFN-TS forecasts for the forecast window (365, 730, mix) with their manifests |
| `artifacts/rehearsal_*` | two rehearsal retrains on the real path (365-day input; mix input), kept as fallbacks |
| `final/` | **the final model, the audited blend**, unchanged since 26 Nov |
| `final_b50/` | exploratory: the B50 forecast and R1's models |
| `protocol_check/` | exploratory: the like-for-like rescore of B50 vs the audited blend (4 Dec 2026) |
| `slides/` | the end-term deck (`DSC10_endterm.pptx` and `.pdf`) once built |
| `figures/`, `report/`, `notebook/`, `docs/` | as named |

## Limits we state with every result
- **Track A's test window is a retrospective test window.** It is fold 4 (9 May-19 Jun 2015), which was also a development fold.
  Every decision that used it was re-taken without it and none changed (ledger section E, `results/leakage_check_without_fold4.csv`);
  Track A's rounds, ridge lambda, sensitivities and column choice used training-only data. The numbers are not an untouched holdout.
- **Folds 1, 4 and 5 are diagnostics,** not untouched test sets.
- **The final model has selection effects it cannot remove:** it was the best of about 125 variants scored on the same folds.
- **B50 and R1 are exploratory.** Sales from the forecast window and the development folds helped choose R1's design
  ([`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md)), so B50's scores are not independently validated.
- **We report no score for the forecast window.** The supplied files have no sales for it.
- **TabPFN-TS is a pretrained model.** Whether the course rules allow it is not verified; it is a question for the instructor.
- **Timings are not final.** They come from a shared server, and an exclusive rerun is still open.
- **No guarantee for trees.** The coreset's accuracy edge over uniform sampling is empirical, small and window-dependent: clear on fold 4, mixed on the untouched-window replication (within run-to-run spread at 25k-50k). The replication is one window with five repeats, retrospective, with shorter and older training data.

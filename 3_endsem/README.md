# CSE558 End-term, group DSC 10: coresets for 42-day hub demand, and a blended forecaster (B50)

Course: CSE558 Data Science, IIIT-Delhi, Monsoon 2026. Dataset: the Shadow Hub database (1,115 retail hubs, daily orders,
1 Jan 2013 to 19 Jun 2015). The raw files are in [`../1_midterm/data/raw`](../1_midterm/data/raw).

## Start here

| Want to | Open |
|---|---|
| Read the study | [`report/main.pdf`](report/main.pdf) |
| See every table and figure rebuilt (laptop or Colab, under a minute) | [`notebook/01_endterm_results.ipynb`](notebook/01_endterm_results.ipynb) |
| Re-run the audited blend and rebuild its forecast (about 10 s) | [`notebook/02_run_frozen_forecaster.ipynb`](notebook/02_run_frozen_forecaster.ipynb) |
| Rebuild the final B50 forecast, without PyTorch | [`notebook/03_run_b50_forecaster.ipynb`](notebook/03_run_b50_forecaster.ipynb) |
| See how B50 was built, and its limits | [`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md) |
| See the like-for-like B50 vs audited-blend check (4 Dec) | [`protocol_check/README.md`](protocol_check/README.md) |
| Build or review the slides | [`docs/PRESENTATION_BRIEF.md`](docs/PRESENTATION_BRIEF.md) (9 slides, slide by slide, with the reasoning); the deck is in `slides/` (`DSC10_endterm.pptx` and `.pdf`) once built |
| Explain the last slide with evidence | [`docs/MODEL_EVIDENCE.md`](docs/MODEL_EVIDENCE.md) |
| Check what is finished and what the team still needs to do | [`docs/FINAL_CHECKLIST.md`](docs/FINAL_CHECKLIST.md) |
| Take over the remaining work | [`docs/TEAM_HANDOVER.md`](docs/TEAM_HANDOVER.md) |

All three notebooks start with a setup cell. When they are opened outside the repository (for example on Colab), it clones the
repository with a sparse checkout of `3_endsem/` and the raw data, and installs any missing package.

**The B50 rebuild is complete.** Its purpose was to save R1's 12 models and make their forecast reproducible locally. It
retains the chosen recipe and closely reproduces the earlier B50 forecast; it is not a new model comparison or a remedy for
the design-selection limitation described below. The report and model package are ready for the team's remaining review,
slides and submission tasks in the final checklist.

## Two tracks and four models

| Name | What it is | Used for |
|---|---|---|
| `cs02` | LightGBM: 63 leaves, feature fraction 0.2, row bagging 0.85, min child 80, learning rate 0.05, 1184 rounds | **x\*** of the coreset study (Track A, the course rubric), with ridge as the second model |
| `hp17` | The same LightGBM, tuned: 255 leaves, feature fraction 0.15, min child 160, L2 24.1, learning rate 0.025, 1000 rounds | The trees in the audited blend |
| Audited blend (frozen 26 Nov) | `expm1(0.8 * mean over 3 seeds of log1p(hp17) + 0.2 * log1p(TabPFN-TS))`. TabPFN-TS is the equal log mix of its 365- and 730-day contexts, 0.10 each. Closed days = 0 | Half of B50; its forecast is `final/submission_final.csv` |
| **B50 (final)** | `expm1(0.5 * log1p(audited blend) + 0.5 * log1p(R1))`. R1 is 70% six LightGBM models and 30% six embedding networks, using the recipe from our study of the public Rossmann data. **Test-period sales helped choose R1's design, but weren't used to train the models for the scores shown, so its gains may be optimistic** | `final_b50/submission_b50.csv` for 20 Jun-31 Jul 2015. Development scores only (Track B) |

B50 is not coreset-ed, and we haven't run a coreset of R1. TabPFN-TS is pretrained and reads each hub's history at prediction time, so it has no
training loss and no rows to weight. The rubric also needs the same model refitted for every summary.

## Deliverables

| File | What it is |
|---|---|
| [`report/main.pdf`](report/main.pdf) | The end-term report; B50's equation is in section 6. Sources: `report/main.tex` and `report/b50_overview.tex` |
| [`notebook/`](notebook/) | `01_endterm_results.ipynb` (results, gate, leakage check), `02_run_frozen_forecaster.ipynb` (audited blend) and `03_run_b50_forecaster.ipynb` (final B50), all executed |
| [`code/`](code/) | All code: end-term experiments, coreset, model training, TabPFN-TS member, final retrain, sanity checks, audit, leakage check, figures |
| [`final_b50/`](final_b50/) | **Final B50 forecast**, R1's 12 saved models, their inputs, and a manifest with SHA-256 |
| [`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md) | How B50 was built, its checks, and why its gains may be optimistic |
| [`protocol_check/`](protocol_check/) | The like-for-like rescore of B50 vs the audited blend (audited trees retrained on every origin, as R1 and the final retrain are): scores, checks, derived numbers and the logs. Source of the 0.1119 / 0.1060 / 5.3% figures |
| [`final/`](final/) | Audited blend: three LightGBM boosters (gzip), their exact input matrix (`forecast_matrix_open.parquet`), the forecast file, a manifest with SHA-256, the freeze record and the checks |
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
| Coreset at m = 50,000 rows (4.4%) vs uniform | 0.1070 vs 0.1102 test RMSLE; 2.75x vs 5.18x end-to-end speed-up |
| Coreset vs uniform, LightGBM | better at every size from 5k to 200k; tie at 2k |
| Total sensitivity S / largest roughness alpha | 2.47 / 2.45 (LightGBM), 2.12 / 1.01 (ridge) |
| Slope ratio Plot 5 / Plot 3 | 0.66 ridge (theory about 0.5), 0.33 LightGBM (no guarantee for trees) |
| Features the trees use (split gain) | hub x weekday x promotion profile 46%, rolling order windows 22%, promotion calendar 8% |
| Fold 4 = end-term test window | Track A and audited-blend decisions re-taken without fold 4: none changes (`results/leakage_check_without_fold4.csv`). This check does not cover R1's design history |
| **B50 vs audited blend, mean RMSLE on folds 1-4, like for like** | **0.1119 -> 0.1060** (5.3% lower; 3.9% on ordinary days). R1 alone is 0.1040. The gain may be optimistic because test-period sales helped choose R1's design (`protocol_check/prodprotocol_mean_f1-4.csv`). First scored as 0.1129 -> 0.1057 (6.3%), with audited trees trained without the last six weeks of origins (`results/b50_fold_scores.csv`) |
| Audited blend vs like-for-like baseline | +0.0045 RMSLE on development folds 2-4 (each seed 0.0046-0.0047); passes every gate condition, also without fold 4 |

## Frozen protocol (fixed before scoring)
- **Metric:** RMSLE (RMSE of log1p) and R² on the log scale. Closed days are kept with prediction 0, and RMSLE without open-but-zero rows is also reported.
- **Seeds:** 20260807, 20260808, 20260809. Noise floor: 0.0012 (seed-to-seed).
- **Gate:** folds 2-4 mean gain >= 0.0024; >= 2 of 3 folds improve; same sign on all seeds; holds without open-zero rows; fold 5 checked.
- **End-term:**
  - Split: train = every origin whose 42-day label window ends on or before 27 Mar 2015; test = 9 May-19 Jun 2015 (46,830 rows). The origin of 27 Mar (labels 28 Mar-8 May) is a training-only holdout, used once to set x\*'s number of rounds and ridge's lambda; origins overlapping it are purged.
  - Identical model settings at every summary size.
  - 5 repeats with new seeds; medians with min-max bands; uniform on every plot.
  - Test rows are never used for fitting, sampling probabilities or column choice.

## Run
```bash
pip install -r requirements.txt
python code/model/predict_b50.py               # rebuild the final B50 forecast from its saved models
python code/b50_audit.py                       # recompute the B50 development scores
python code/model/predict_frozen.py            # rebuild the audited blend (exact)
python code/freeze_audit.py && python code/leakage_check.py && python code/feature_importance.py && python code/make_figures.py
python code/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebook/*.ipynb
python -m pytest -q code                        # unit tests
cd report && tectonic main.tex
```
The heavy steps (origin tables, 260 end-term fits, TabPFN-TS, final retrain) need the server; see `docs/REPRODUCIBILITY.md`.

## Folder map

| Folder | Contents |
|---|---|
| `code/endterm/` | `endterm_exp.py` (split, x\*, sampling, coreset, timing), `coreset.py`, `make_plots.py`, `test_coreset.py` |
| `code/model/` | `exp_runner.py` (recipes, folds), `helpers.py`, `blend.py`, `predict_b50.py` (rebuild B50), `b50/` (R1 recipe and packaging), `predict_frozen.py` (re-run the audited blend), `g8_final/` (final retrain, input-matrix export, sanity checks, tests), `g10_neural/` (TabPFN-TS), `g6c_blend/` (Optuna study) |
| `code/src/` | feature pipeline used for every run (origin tables, folds, forecast frame) |
| `code/` | `b50_audit.py`, `freeze_audit.py`, `leakage_check.py`, `feature_importance.py`, `make_figures.py`, `build_notebook.py`, tests |
| `results/` | end-term results, speed-up, slopes, search tables (20 configs, 80 Optuna trials, 5 finalists, TabPFN grid), audit outputs, leakage check, feature importance, ledger |
| `artifacts/oof/` | out-of-fold predictions: `cs02` and `hp17` (3 seeds, folds 1-5), TabPFN-TS 365 and 730 days, `base` vs `cs02` screening runs; `b50_f1-5.csv.gz` (audited blend and R1 on folds 1-5) |
| `artifacts/test_window/` | TabPFN-TS forecasts for the forecast window (365, 730, mix) with their manifests |
| `artifacts/rehearsal_*` | two rehearsal retrains on the real path (365-day input; mix input), kept as fallbacks |
| `final/` | the audited blend, unchanged since 26 Nov |
| `final_b50/` | the final B50 forecast and R1's models |
| `protocol_check/` | the like-for-like rescore of B50 vs the audited blend (4 Dec 2026) |
| `slides/` | the end-term deck (`DSC10_endterm.pptx` and `.pdf`) once built |
| `figures/`, `report/`, `notebook/`, `docs/` | as named |

## Limits we state with every result
- **Fold 4 is also the end-term test window.** No decision changes without it, but the end-term numbers are development-fold results, not an untouched holdout.
- **Folds 1, 4 and 5 are diagnostics,** not untouched test sets.
- **B50's gains may be optimistic.** Sales from the test periods helped choose R1's design ([`docs/B50_PROVENANCE.md`](docs/B50_PROVENANCE.md)).
- **We report no score for the forecast window.** The supplied files have no labels for it. The public source does, but those sales
  helped choose R1's design, so a score there wouldn't be a fair test.
- **Timings are not final.** They come from a shared server, and an exclusive rerun is still open.
- **No guarantee for trees.** The coreset's advantage for LightGBM is empirical.

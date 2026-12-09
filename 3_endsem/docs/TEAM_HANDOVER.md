# Team handover: finish the CSE558 end-term (group DSC 10)

Paste this whole file into your agent, or read it yourself, before touching anything. State as of **30 Nov 2026**, updated **4 Dec 2026** (like-for-like B50 numbers, the corrected Track A split, and a deck
built in `3_endsem/slides/`) and **9 Dec 2026** (B50 demoted to exploratory; Track A's test window relabelled; read
`docs/METHODOLOGY_FIXES.md` first). The
repository is `github.com/kushiiitd05/ShadowDsc10-ShadowHub`, and everything for the end-term is in `3_endsem/` on `main`.

**Deadlines:** submission **8 Dec 2026**. Presentations **9-10 Dec 2026**: 7 minutes of talk, then 3 minutes of
questions, with 6-9 slides.

## 1. What is finished (do not redo)
- **The study.** Coreset experiments (Track A) and the forecaster (Track B) are run and packaged. The audit and acceptance
  conditions have different scopes; do not read the saved-model checks as approval of every design decision.
  - **The final model is the audited blend** (frozen 26 Nov): `hp17` x 3 seeds blended 0.8/0.2 with TabPFN-TS. Its forecast is
    `final/submission_final.csv`. From 30 Nov to 5 Dec we planned to submit B50 (50% audited blend, 50% R1) instead. On 6-9 Dec
    that was reversed: R1's design was partly chosen using public sales from the forecast window and development folds, so B50
    is exploratory research, not the submitted model.
  - The 26 Nov **GO** decision covers the audited blend. A retrain of the audited blend is not bit-identical.
  - No more model experiments are planned. The only run left is the timing rerun in section 4.
- **The report.** `report/main.pdf` (source `report/main.tex`). It includes:
  - a reading guide (two tracks);
  - the leakage check;
  - why these features;
  - why the blend is not coreset-ed;
  - every negative result.
- **Three executed notebooks.** They run on a laptop or Colab and clone the repository themselves if needed.
  - `notebook/01_endterm_results.ipynb` rebuilds every table and figure, the gate and the leakage check.
  - `notebook/02_run_frozen_forecaster.ipynb` loads the frozen models and rebuilds the final model (the audited blend) exactly.
  - `notebook/03_run_b50_forecaster.ipynb` rebuilds the exploratory B50 forecast, without PyTorch.
- **B50 (exploratory, not submitted)** is in `final_b50/`: the forecast, R1's 12 models, their inputs and the manifest.
  `docs/B50_PROVENANCE.md` explains how it was built and why it was demoted. The rebuild saved reproducible models; it did not
  create a new recipe or remove the design-selection limit.
- **The final model, the audited blend,** is in `final/`:
  - three LightGBM boosters, gzipped;
  - their exact input matrix;
  - the forecast file;
  - the SHA-256 manifest;
  - the freeze record and the checks.
- **The slide plan.** `docs/PRESENTATION_BRIEF.md` covers 9 slides, slide by slide: the claim, figure, notation, script,
  reasoning and source file, plus a question sheet and a "do not say" list.
- **Tests.** `python -m pytest -q code` from `3_endsem/` runs all the unit tests.
- **The last-slide evidence.** `docs/MODEL_EVIDENCE.md` gives the supporting EDA, a comparison on matching dates and rows,
  and the exact squared-error identity for the final blend. The B50 comparison there is a labelled exploratory section.
- **Final status and teammate message.** `docs/FINAL_CHECKLIST.md` records the technical checks and the tasks already left to
  the team. The slide plan is complete, and a deck has been built from it in `3_endsem/slides/` (`DSC10_endterm.pptx` and
  `.pdf`); the teammates review it.
- **Like-for-like check (4 Dec, exploratory).** `protocol_check/` rescored B50 against the audited blend with the audited trees
  retrained on every origin, as R1 and the final retrain are. It also gives the audited blend's production-way score, 0.1119
  (0.1129 as frozen). B50's own 5.3% is not independently validated and is not quoted as an improvement. Read
  `protocol_check/README.md`.

## 2. Read in this order
0. `docs/METHODOLOGY_FIXES.md` (what changed on 6-9 Dec and why), then `docs/B50_PROVENANCE.md` (status section at the top).
1. `docs/PRESENTATION_BRIEF.md`, section 0 ("the confusions we cleared"), then the rest.
2. `report/main.pdf`, especially the reading guide in section 1, the leakage box and section 8 (the questions).
3. `README.md`: the folder map and the headline numbers.
4. `results/experiment_ledger.md` and `docs/FREEZE_AUDIT.md`, only if you need to defend a choice in the questions.

## 3. The model in one paragraph (say it the same way everywhere)

**Track A, the rubric.**
- $x^\*$ is LightGBM `cs02`, trained on a fixed time split: train = every origin whose 42-day label window ends on or before 27 Mar 2015
  (the 27 Mar origin, labels 28 Mar-8 May, is a training-only holdout used once to set the number of rounds and ridge's
  lambda; origins overlapping it are purged); test = 9 May-19 Jun 2015 (46,830 rows, labelled). That window was also
  development fold 4, so call it a **retrospective test window**, not an untouched test set. Every decision that used it was
  re-taken without it and none changed; the rounds, ridge lambda, sensitivities and column choice used training data only.
- Ridge is the second model.
- The sensitivity coreset at 50k rows gives 0.1070 against 0.1102 for uniform and 0.1022 for the full model. It is 2.75x
  faster on fold 4. Track A compares sampling methods under one fixed model. **It partly replicates** on an untouched autumn-2014
  window (20 of 24 pre-registered criteria, 5 of 7 headline criteria): the coreset tracks the full model better (Plots 3 and 5, S,
  slopes, columns, 4.24x speed-up at 50k), but its accuracy edge over uniform is small and window-dependent (+0.0008 at 50k there;
  uniform at 100k beat the 50k coreset). Do not say the coreset "beats uniform at every size" or that sampling barely matters
  for ridge (`docs/TRACKA_REPLICATION_RESULTS.md`).

**Track B, what we submit.**
- **The audited blend** (frozen 26 Nov): `hp17` (the tuned LightGBM) x 3 seeds, blended 0.8/0.2 in log space with TabPFN-TS (its
  365- and 730-day contexts, 0.10 each). It gains +0.0045 over `cs02` on folds 2-4 and passes a gate fixed in advance, also
  with fold 4 removed. Forecast: `final/submission_final.csv`.
- Mean RMSLE on folds 1-4: **0.1129 as frozen**; 0.1119 with its trees retrained on every origin (production-way rescore).
  Earlier blend 0.1250.
- **Exploratory, not submitted:** R1 (six LightGBM models and six embedding networks, from our own study of the public Rossmann
  data) and B50 (50/50 log blend of the audited blend and R1). R1's design was partly chosen using public sales from the forecast
  window and development folds, so B50's scores are not independently validated. Do not quote B50's 5.3% as an improvement.
- **On slide 9:** use the short footer, "Development results; methods and validation: report §6." Read `docs/B50_PROVENANCE.md`
  for the design-selection history.
- We report no score for 20 Jun-31 Jul 2015.

**Changed since 26 Nov (please correct anything you already wrote):**

| Before | Now | Why |
|---|---|---|
| We submit `hp17` + TabPFN-TS | Still true: **the audited blend is the final model** | Between 30 Nov and 5 Dec we planned to submit B50; that was reversed on 6-9 Dec |
| We submit B50 (50% audited blend, 50% R1) | B50 is **exploratory research**, not submitted | R1's design was partly chosen using public sales from the forecast window and development folds; not independently validated |
| B50 0.1060 vs audited 0.1119 (5.3%) is our headline | The headline is the audited blend: 0.1129 as frozen (0.1119 production-way) | The B50 gain is not independently validated |
| The end-term test set (9 May-19 Jun) | A **retrospective test window**: earlier development fold 4 | Decisions that used it were re-taken without it and none changed, but it is not untouched |
| "No labels, so no test score" | "We report no score for this window" | The supplied files have no sales for it |
| Train = labels up to 8 May 2015 | Train = every origin whose label window ends on or before 27 Mar 2015; the 27 Mar origin is a training-only holdout | That is what `endterm_exp.py` does; the test window (9 May-19 Jun) is unchanged |

## 4. What is left, and who
| # | Task | Owner | How |
|---|---|---|---|
| 1 | Review the deck built in `3_endsem/slides/` (9 slides) | teammates | check it against `docs/PRESENTATION_BRIEF.md`; figures from `figures/*.png`; numbers only from `results/`, `protocol_check/` or the report |
| 2 | Contribution lines in the report header (4 members) | each member | edit the table in `report/main.tex` (about line 130), rebuild with `cd report && tectonic main.tex`, then regenerate the manifest (section 5) |
| 3 | Exclusive-server timing rerun, 1-2 Dec | Kush (server access) | rerun the end-term timing on an idle server; if done, update Plot 2, the speed-up table, report section 4 and slides 4 and 8 |
| 4 | Rehearse with a timer (7:00) and the question sheet | all | brief, sections 1 and 4 |
| 5 | Final check before submitting | one person | section 5 below |
| 6 | Ask the course staff whether TabPFN-TS's pretrained weights are allowed, and check the official rubric | Kush | not verified; the final model (the audited blend) uses TabPFN-TS |
| 7 | Read `docs/METHODOLOGY_FIXES.md` and `docs/B50_PROVENANCE.md` and confirm you agree that the audited blend is the final model | every member | before submitting |
| 8 | Read `docs/TRACKA_REPLICATION_RESULTS.md` and be ready to say "partly replicated" (brief, question sheet) | every presenter | report section 5, slides 3, 4, 7, 8 and B4 |
| 9 | Submit | one person | report PDF + repository link, as the course asks |

## 5. Rules if you edit anything in `3_endsem/`
- Do **not** change `final/`, `final_b50/`, `artifacts/` or `results/` (apart from the timing results after the 1-2 Dec rerun). They are the frozen evidence, and their hashes are recorded.
- After any edit, regenerate the checksum list and verify it:
  ```bash
  cd 3_endsem
  find . -type f ! -name MANIFEST.sha256 ! -name .DS_Store ! -path '*/__pycache__/*' ! -path './.pytest_cache/*' | sed 's|^\./||' | LC_ALL=C sort \
    | xargs shasum -a 256 > MANIFEST.sha256 && shasum -a 256 -c MANIFEST.sha256 | grep -v ': OK$'
  ```
  The second command prints nothing when everything matches.
- Run the wording scan from `docs/REPRODUCIBILITY.md`. It must only hit the "do not say" lists.
- **Never** mention competition platforms, public or leaderboard scores, rankings, "state of the art" or "beat the winner".
  Our numbers are not comparable to anything outside this project.
- **Never** give a score for the 20 Jun-31 Jul window, and never call the 0.1022 test number "unseen" or "untouched".
- Label the final model's scores as development results and cite report section 6 for validation details. B50 and R1 appear only
  in sections labelled exploratory; never call B50 the final or submitted model, or present its 5.3% as an improvement. If
  asked where B50 came from, use the answer in the brief.
- No server names, IP addresses, key paths or personal details other than the group table.
- Commit one file per commit with a clear message, and open a pull request to `main` rather than pushing to it directly.

## 6. Contributions recorded so far
**Kush Tokas (2023296), end-term work.** The files are in `3_endsem/`.

| Contribution | Files |
|---|---|
| Model track: more than 40 ideas tested under a gate fixed in advance; the experiment harness | `results/experiment_ledger.md`, `code/model/exp_runner.py`, `code/model/helpers.py` |
| Searches: 20-config random search, 80-trial Optuna on two servers, 5 finalists on all folds | `results/hp_search_20configs.csv`, `results/g6c_pooled_80_trials.csv`, `results/g6c_finalists_5folds.csv`, `code/model/g6c_blend/` |
| TabPFN-TS member (365- and 730-day contexts, GPU) | `code/model/g10_neural/`, `artifacts/test_window/`, `artifacts/oof/tabpfn*` |
| Freeze: independent gate recomputation, audit, final retrain with hashes, fallbacks | `code/freeze_audit.py`, `docs/FREEZE_AUDIT.md`, `code/model/g8_final/`, `final/` |
| End-term coreset runs (Track A): split, x\*, sampling, sensitivities, timing, Plots 1-5 | `code/endterm/`, `results/endterm_run1_*`, `figures/fig_plot*` |
| Leakage check, feature importance, frozen-model re-run anywhere | `code/leakage_check.py`, `code/feature_importance.py`, `code/model/predict_frozen.py`, `final/forecast_matrix_open.parquet` |
| Exploratory B50: R1 retrain, checks, saved models, rebuild script and disclosure | `code/model/b50/`, `code/model/predict_b50.py`, `code/b50_audit.py`, `final_b50/`, `docs/B50_PROVENANCE.md` |
| Report, notebooks, slide brief, repository | `report/main.tex`, `notebook/`, `docs/PRESENTATION_BRIEF.md`, `README.md` |

The other members add their own lines here and in the report header.

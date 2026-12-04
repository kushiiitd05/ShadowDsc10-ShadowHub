# Team handover: finish the CSE558 end-term (group DSC 10)

Paste this whole file into your agent, or read it yourself, before touching anything. State as of **30 Nov 2026**, updated **4 Dec 2026** (like-for-like B50 numbers, the corrected Track A split, and a deck
built in `3_endsem/slides/`). The
repository is `github.com/kushiiitd05/ShadowDsc10-ShadowHub`, and everything for the end-term is in `3_endsem/` on `main`.

**Deadlines:** submission **8 Dec 2026**. Presentations **9-10 Dec 2026**: 7 minutes of talk, then 3 minutes of
questions, with 6-9 slides.

## 1. What is finished (do not redo)
- **The study.** Coreset experiments (Track A) and the forecaster (Track B) are run and packaged. The audit and acceptance
  conditions have different scopes; do not read the saved-model checks as approval of every design decision.
  - **The final forecaster is B50**: 50% the audited blend (frozen 26 Nov) and 50% R1. This replaces the earlier plan to submit
    the audited blend alone.
  - The 26 Nov **GO** decision covers the audited blend, not R1. A retrain of the audited blend is not bit-identical.
  - No more model experiments are planned. The only run left is the timing rerun in section 4.
- **The report.** `report/main.pdf` (source `report/main.tex`). It includes:
  - a reading guide (two tracks);
  - the leakage check;
  - why these features;
  - why the blend is not coreset-ed;
  - every negative result.
- **Three executed notebooks.** They run on a laptop or Colab and clone the repository themselves if needed.
  - `notebook/01_endterm_results.ipynb` rebuilds every table and figure, the gate and the leakage check.
  - `notebook/02_run_frozen_forecaster.ipynb` loads the frozen models and rebuilds the audited blend exactly; it is half of B50.
  - `notebook/03_run_b50_forecaster.ipynb` rebuilds the final B50 forecast, without PyTorch.
- **B50** is in `final_b50/`: the forecast, R1's 12 models, their inputs and the manifest. `docs/B50_PROVENANCE.md` explains how
  it was built. The rebuild saved reproducible models; it did not create a new recipe or remove the design-selection limit.
- **The audited blend** is in `final/`:
  - three LightGBM boosters, gzipped;
  - their exact input matrix;
  - the forecast file;
  - the SHA-256 manifest;
  - the freeze record and the checks.
- **The slide plan.** `docs/PRESENTATION_BRIEF.md` covers 9 slides, slide by slide: the claim, figure, notation, script,
  reasoning and source file, plus a question sheet and a "do not say" list.
- **Tests.** `python -m pytest -q code` from `3_endsem/` runs all the unit tests.
- **The last-slide evidence.** `docs/MODEL_EVIDENCE.md` gives the supporting EDA, a comparison on matching dates and rows,
  and the exact squared-error identity for the blend. Keep these model improvements on slide 9.
- **Final status and teammate message.** `docs/FINAL_CHECKLIST.md` records the technical checks and the tasks already left to
  the team. The slide plan is complete, and a deck has been built from it in `3_endsem/slides/` (`DSC10_endterm.pptx` and
  `.pdf`); the teammates review it.
- **Like-for-like check (4 Dec).** `protocol_check/` rescored B50 against the audited blend with the audited trees retrained
  on every origin, as R1 and the final retrain are. The gain is 5.3% (it was first scored as 6.3% with different training
  protocols); B50 still passes every check. Read `protocol_check/README.md`; quote only the like-for-like numbers.

## 2. Read in this order
0. `docs/B50_PROVENANCE.md`. **Read this before quoting any B50 number.**
1. `docs/PRESENTATION_BRIEF.md`, section 0 ("the confusions we cleared"), then the rest.
2. `report/main.pdf`, especially the reading guide in section 1, the leakage box and section 8 (the questions).
3. `README.md`: the folder map and the headline numbers.
4. `results/experiment_ledger.md` and `docs/FREEZE_AUDIT.md`, only if you need to defend a choice in the questions.

## 3. The model in one paragraph (say it the same way everywhere)

**Track A, the rubric.**
- $x^\*$ is LightGBM `cs02`, trained on a fixed time split: train = every origin whose 42-day label window ends on or before 27 Mar 2015
  (the 27 Mar origin, labels 28 Mar-8 May, is a training-only holdout used once to set the number of rounds and ridge's
  lambda; origins overlapping it are purged); test = 9 May-19 Jun 2015 (46,830 rows, labelled).
- Ridge is the second model.
- The sensitivity coreset at 50k rows gives 0.1070 against 0.1102 for uniform and 0.1022 for the full model. It is 2.75x
  faster.

**Track B, what we submit.**
- **B50 = 50% audited blend + 50% R1**, blended in log space.
  - The audited blend is `hp17` (the tuned LightGBM) x 3 seeds, blended 0.8/0.2 with TabPFN-TS (its 365- and 730-day contexts,
    0.10 each). It gains +0.0045 over `cs02` on folds 2-4 and passes a gate fixed in advance, also with fold 4 removed.
  - R1 is six LightGBM models (70%) and six embedding networks (30%). Its recipe comes from our own study of the public
    Rossmann data, the source of this dataset. We retrained it on the supplied files.
- Mean RMSLE on folds 1-4, like for like (audited trees retrained on every origin): audited blend 0.1119, R1 alone 0.1040,
  **B50 0.1060** (5.3% lower than the audited blend). Earlier blend 0.1250. History: first scored as 0.1129 -> 0.1057 (6.3%),
  with audited trees trained without the last six weeks of origins.
- **On slide 9:** use the short footer, "Development results; methods and validation: report §6." The spoken script covers the
  changes, scores and supporting evidence. Read `docs/B50_PROVENANCE.md` for the full design-selection history and questions.
- We report no score for 20 Jun-31 Jul 2015.

**Changed since 26 Nov (please correct anything you already wrote):**

| Before | Now | Why |
|---|---|---|
| We submit `hp17` + TabPFN-TS | We submit **B50**; that blend is now half of it | Kush chose it, and it passed all four checks. **Every member should read the limit and confirm they agree before we submit** |
| Slide 9 shows +0.0045 | Slide 9 shows the matched-window table, the four-fold gain, supporting EDA and blend equation | Each score identifies its evaluation window; the footer links the methods and validation record |
| "No labels, so no test score" | "We report no score for this window" | The supplied files have no labels, but the public source does |
| Never mention Rossmann | Name Rossmann as the data source and the source of R1's recipe | We need to credit the source and explain the limit |
| `cs02` and ridge for the coresets | No change | R1's design isn't independent of the end-term test |
| Train = labels up to 8 May 2015 | Train = every origin whose label window ends on or before 27 Mar 2015; the 27 Mar origin is a training-only holdout | That is what `endterm_exp.py` does; the test window (9 May-19 Jun) is unchanged |
| B50 0.1057 vs audited 0.1129 (6.3%) | B50 0.1060 vs audited 0.1119 (5.3%), like for like | The first scoring compared two training protocols; see `protocol_check/` |
| "B50 is better in all five folds" | B50 beats the audited blend on all five folds; R1 alone has the lower mean (0.1040 vs 0.1060 on folds 1-4) | We keep B50 because R1 carries the design contamination and the preset rule chose B50 |

## 4. What is left, and who
| # | Task | Owner | How |
|---|---|---|---|
| 1 | Review the deck built in `3_endsem/slides/` (9 slides) | teammates | check it against `docs/PRESENTATION_BRIEF.md`; figures from `figures/*.png`; numbers only from `results/`, `protocol_check/` or the report |
| 2 | Contribution lines in the report header (4 members) | each member | edit the table in `report/main.tex` (about line 130), rebuild with `cd report && tectonic main.tex`, then regenerate the manifest (section 5) |
| 3 | Exclusive-server timing rerun, 1-2 Dec | Kush (server access) | rerun the end-term timing on an idle server; if done, update Plot 2, the speed-up table, report section 4 and slides 4 and 8 |
| 4 | Rehearse with a timer (7:00) and the question sheet | all | brief, sections 1 and 4 |
| 5 | Final check before submitting | one person | section 5 below |
| 6 | Ask the course staff whether TabPFN-TS's pretrained weights are allowed, and check the official rubric | Kush | do this before 5 Dec; both the audited blend and B50 use TabPFN-TS |
| 7 | Read `docs/B50_PROVENANCE.md` and confirm you agree to submit B50 with its limit | every member | by 5 Dec |
| 8 | Submit by 8 Dec | one person | report PDF + repository link, as the course asks |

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
- **Never** give a score for the 20 Jun-31 Jul window, and never call the 0.1022 test number "unseen".
- Label B50 and R1 scores as development results and cite report section 6 for validation details. Do not call either an
  independent test or say the EDA selected R1's recipe. If asked where B50 came from, use the answer in the brief.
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
| B50: R1 retrain, checks, saved models, rebuild script and disclosure | `code/model/b50/`, `code/model/predict_b50.py`, `code/b50_audit.py`, `final_b50/`, `docs/B50_PROVENANCE.md` |
| Report, notebooks, slide brief, repository | `report/main.tex`, `notebook/`, `docs/PRESENTATION_BRIEF.md`, `README.md` |

The other members add their own lines here and in the report header.

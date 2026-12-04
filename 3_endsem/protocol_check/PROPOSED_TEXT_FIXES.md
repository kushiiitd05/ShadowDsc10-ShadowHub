# Proposed text fixes for the end-term (for the team to approve)

**Status 4 Dec: items 1-5 applied on branch exp/dec04-improve; 6-7 noted.** Where a suggested wording below quotes first-scoring
numbers (for example 0.1057 in item 3), the applied text uses the like-for-like values (0.1040 vs 0.1060 on folds 1-4).

Found in a read-only review on 4 Dec 2026, and checked against the code. Each fix gives the place, what the text says now,
what is true, and suggested wording.

## 1. The training cutoff is 27 Mar 2015, not 8 May 2015 (Track A split)

**Where:**
- `report/main.tex` lines 179–181 and the "Training-origin purge" bullet (line ~191)
- `docs/PRESENTATION_BRIEF.md` line 104
- `docs/TEAM_HANDOVER.md` line 52

**Now:** "Train = every origin whose 42-day label window ends on or before 8 May 2015".

**True:**
- `endterm/endterm_exp.py` calls `exp_runner.prepare_fold(root, 4, ...)`, and that calls `split_holdout`. The last origin
  (origin 27 Mar, labels 28 Mar–8 May) becomes the tuning holdout for rounds and ridge lambda.
- Every origin whose label window reaches the holdout is purged.
- The script's own docstring says "minus the tuning holdout".
- Training is therefore 29 origins, 1,133,640 open positive rows, with labels to 27 Mar 2015. A true 8 May split would be
  33 origins and 1,284,994 rows.

**Suggested:** "Train = every origin whose 42-day label window ends on or before 27 Mar 2015 (the last origin before the
test window, origin 27 Mar with labels 28 Mar–8 May, is held out to choose the number of rounds and ridge's λ, and origins overlapping it are
purged); test = 9 May–19 Jun 2015."

## 2. B50 vs audited: say that the training protocols differed, and give the like-for-like number

**Where:**
- `report/b50_overview.tex` line 71 ("6.3%")
- `docs/B50_PROVENANCE.md` line 67
- `docs/MODEL_EVIDENCE.md` line 52
- `docs/RESEARCH_REPORT.md` line 52
- `docs/FINAL_CHECKLIST.md` line 47

**True:** see `protocol_check/README.md`. Like for like, the audited blend's folds 1–4 mean is 0.1119, not 0.1129. B50's
gain is 5.3%, not 6.3%. B50 still passes every check and is still chosen over R1.

**Suggested addition:** "The audited blend's development forecasts were trained without their last six weeks of origins,
because the early-stopping holdout was purged even with fixed rounds; R1 used every origin. Retrained like for like, the
audited blend scores 0.1119 and B50's gain is 5.3% (3.9% on ordinary days); B50 still passes every check
(`protocol_check/`)."

## 3. "B50 is better in all five folds" (question sheet: "Why not R1 alone?")

**Where:** `docs/PRESENTATION_BRIEF.md` line 290. Also check `report/b50_overview.tex` line 112 ("improved on ordinary days
in all five folds").

**True:**
- B50 beats the *audited blend* on all five folds, all rows.
- R1 alone beats B50 on folds 1, 3, 4 and 5, and on the folds 1–4 mean (0.1040 vs 0.1057). The hub-bootstrap difference is
  +0.0020 [0.0016, 0.0023].
- Like for like, B50's ordinary-day gain is positive on 4 of 5 folds: fold 2 is −0.0026.

**Suggested answer:** "R1 alone has the lower average (0.1040 vs 0.1057 on folds 1–4). We still chose B50, because R1's
design was partly chosen using test-period sales, and our pre-set rule picked B50 unless R1's ordinary-day gain was
≥0.0010 higher (it was 0.0005 higher). B50 keeps half of its weight on the audited, uncontaminated blend."

## 4. "R1's 70/30 split wasn't tuned on this project's folds"

**Where:** `docs/B50_PROVENANCE.md` line 16.

**True:** the Rossmann study's validation window 27 Apr–13 Jun 2015 covers 36 of fold 4's 42 days. The limitation table in
the same document already says so.

**Suggested:** "R1's 70/30 split came from our Rossmann study; it wasn't tuned on this project's folds, although one of that
study's validation windows overlaps fold 4 by date (see the limitation below)."

## 5. Words the team's own rules forbid

**Where:**
- `docs/B50_PROVENANCE.md` lines 21–22: "a first-place write-up" and a URL containing "kaggle".
- The repo also contains `2_future_work_progress/kaggle_modelling/`, "Kaggle" in the root README, and `/tmp/kaggle_comp_mpl`
  in the code.
- The wording scan in `docs/REPRODUCIBILITY.md` line 92 doesn't search for "kaggle", "first-place" or "winner".

**Suggested:**
- "a published solution write-up (G. Jacobusse)".
- Cite the network method as "github.com/qclijun (Rossmann entity-embedding project)", or keep the URL and accept it.
- Add `kaggle|first-place|winner` to the scan regex.

## 6. Report robust numbers next to all-row RMSLE

One open-but-zero row carries 12–20% of B50's squared error in folds 1, 2 and 4, and 9 rows carry 63% in fold 5. For
slide 9's backup, add the folds 1–4 mean on ordinary days and with open-zero rows excluded (`protocol_check/README.md`).

## 7. Minor
- RESEARCH_REPORT says folds "start on" their origin dates. Their windows start the next day.
- `code/src/model_pipeline.py` `fit_lightgbm` / `fit_catboost` early-stop on the evaluated fold. They are unused for
  reported numbers, but a comment saying "legacy, not used" would prevent questions.

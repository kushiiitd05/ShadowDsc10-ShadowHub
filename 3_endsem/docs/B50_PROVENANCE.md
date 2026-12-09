# How B50 was built, and how to read its scores

## Status change, 6-9 Dec 2026: B50 is exploratory research, not the submitted model

**B50 and R1 have been removed from the primary results. The final model is the audited blend** (`hp17` LightGBM x 3 seeds,
blended 0.8 / 0.2 in log space with TabPFN-TS, frozen 26 Nov 2026 in `final/`). Its forecast for 20 Jun-31 Jul 2015 is
[`../final/submission_final.csv`](../final/submission_final.csv) (SHA-256 `7d44a050...4484`). Everything below this section is the
original 30 Nov record. It is kept word for word as history, so wherever it calls B50 "final", read "was our final forecaster
until 6 Dec".

**Why.**
- R1's architecture and feature recipe were chosen in an outside study that used the public source data.
- That study scored its feature comparisons on **20 Jun-31 Jul 2015, which is our forecast window**, and used validation
  windows that overlap development fold 4 and other development folds (details in the tables below).
- Retraining R1 on the project files, as the rebuild did, cannot remove this. The choices are already inside the recipe.
- So B50's development gain (0.1060 against 0.1119 for the audited blend, like for like, "5.3%") is **not independently
  validated**. Our disclosure said so, but a gain that we cannot validate should not be the headline of the submitted model.
  The earlier decision (30 Nov-5 Dec) to submit B50 with a warning is therefore reversed.

**What replaced it.** The audited blend. Its decisions used only the project's folds and are in
`../results/experiment_ledger.md` and `FREEZE_AUDIT.md`. It was frozen on 26 Nov 2026, two days before the outside study began.
Mean development RMSLE on folds 1-4 (all rows):

| Audited blend | RMSLE | Use |
|---|---|---|
| **As frozen** (trees trained without the last six weeks of origins; the number the freeze gate used) | **0.1129** | primary figure |
| Production-way rescore (trees retrained on every origin; `../protocol_check/`) | 0.1119 | like for like with the production retrain; labelled as a rescore |

For scale: the like-for-like `cs02` baseline scores 0.1170 and the earlier three-model blend 0.1250.

**What B50 and R1 are now.** Exploratory research: *design partly chosen using public sales from the forecast window and
development folds; not independently validated; not the submitted model.* All code, the 12 saved R1 models, `final_b50/`,
`protocol_check/` and the scores stay in the repository, and nothing in the frozen folders was changed. B50 numbers appear
only in places labelled exploratory: the report's Appendix A, a backup slide, notebooks 1 (section 9) and 3, the exploratory
sections of the other docs, this file and `protocol_check/`.
**We do not present 5.3% (or 6.3%) as an improvement.** We also cannot say whether B50 would have won on data that played no
part in R1's design.

**What the final model does not claim.** The audited blend has its own limits: it was the best of about 125 variants scored on
the same folds; fold 4 is also a development fold; folds 1, 4 and 5 are diagnostics; whether TabPFN-TS (a pretrained model) is
allowed by the course rules is not verified; and we report no score for the forecast window. See `METHODOLOGY_FIXES.md` for the
change log and the open items.

---

## Original record, written 30 Nov 2026 (kept as history; superseded where it calls B50 "final")
*Written 30 Nov 2026. Read this before quoting a B50 number.*

## What B50 is
B50 is our final forecaster. It's the equal log-space blend of two forecasts, with closed days set to 0:

| Half | What's in it | Share of B50 |
|---|---|---|
| **Audited blend** (frozen 26 Nov 2026, `final/`) | `hp17` LightGBM x 3 seeds | 40% |
| | TabPFN-TS, 365/730-day mix | 10% |
| **R1** (`final_b50/`) | Six LightGBM models with 135 features | 35% |
| | Six embedding networks | 15% |

We fixed the 50/50 split before scoring the blend and didn't try any other. R1's 70/30 split came from the study below; it
wasn't tuned on this project's folds, although one of that study's validation windows (27 Apr-13 Jun 2015) overlaps fold 4 by date (see the limitation below).

## Where R1's design came from
R1 uses the recipe from our own study of the **public Rossmann Store Sales data**. The midterm report identifies that data as
the source of our files. All 970,379 rows of `orders_train.csv` match its rows up to 19 Jun 2015. That study credits two
published sources for its ideas: a published solution write-up (G. Jacobusse) and entity embeddings (Guo and Berkhahn,
arXiv:1604.06737). Its network follows a method described by the qclijun Rossmann entity-embedding project on GitHub, without using that
project's code or predictions.

For R1, we set the horizon to 42 days, used forecast origins 14 days apart and trained on squared error of log1p orders. We
then retrained it from scratch on the files supplied for this project. The recipe's state and weather inputs are held constant.

## The limitation: test-period sales helped choose the design
**No model was trained on sales from the period it is scored on.** Automated tests changed every later sales and session value
and confirmed that no R1 input or training target changed. But sales from our test periods did help choose R1's design:

| Period | How its sales were used |
|---|---|
| **20 Jun-31 Jul 2015** (the forecast window) | An early feature comparison was scored on exactly these dates. It selected the version that includes R1's 30 schedule features and 2 store-cluster features. Two later studies used 14 Jun-31 Jul 2015. They supported building training features as of each forecast origin, and adding the 18 history and ridge features. |
| **9 May-13 Jun 2015** (most of the end-term test window, fold 4) | Part of a validation window used to choose the final recipe. |
| **Dates in the other development folds, including summer 2014** | Parts of other validation windows used in that study. |

We found this after scoring R1 and B50. The leakage tests check what a model reads, so they can't detect this kind of selection.
We can't undo it by rescoring. **R1's and B50's gains may therefore be optimistic on every fold, and they aren't independent
test results.** The audited blend was frozen on 26 Nov 2026, two days before that study's first script. The coreset study
(Track A) uses `cs02` and ridge, so it isn't affected.

## The checks
We set these rules after seeing R1 on folds 2-4, but before scoring R1 on folds 1 and 5 or scoring B50 at all. The gains are
measured against the audited blend. `code/b50_audit.py` recomputes them from the saved forecasts.

**Like for like (4 Dec 2026).** The audited forecasts used in the first scoring came from trees trained without the last six
weeks of origins (the early-stopping holdout was purged even with fixed rounds), while R1 and the final retrain use every origin.
We reran the audited trees the production way (the frozen `final_retrain.py`, 5 folds x 3 seeds, same recipe `hp17`, same
TabPFN-TS mix of 0.2), rescored B50, and changed no weight or rule. B50 still passes all six checks
(`protocol_check/b50_checks_reported_vs_prod.json`). The B50 column below shows both scorings; the R1 column is as first scored,
except that R1's ordinary-day gain is +0.0050 like for like.

| Check | Needed | B50, first scoring | B50, like for like | R1, first scoring |
|---|---|---|---|---|
| Fold 5 (summer 2014), days with sales | at least +0.0012 | +0.0071 | +0.0064 | +0.0111 |
| Fold 5, all rows | above 0 | +0.0035 | +0.0030 | +0.0051 |
| Ordinary days: mean gain over five folds | above 0 | +0.0053 | +0.0045 | +0.0051 |
| Ordinary days: folds improved | at least 3 | 5 | 4 | 4 |
| Fold 1, all rows | no worse than -0.0020 | +0.0087 | +0.0104 | +0.0124 |
| Folds 2-4, mean gain on all rows | at least +0.0020 | +0.0066 | +0.0045 | +0.0077 |

Ordinary days are open days with sales. They leave out Carnival, the period around Easter and dates within 3 days of a public
holiday. Both candidates passed. The rule chose B50 unless R1's mean gain on ordinary days was at least 0.0010 higher, and it
wasn't: R1's gain minus B50's is +0.0005 like for like (it was -0.0002 in the first scoring). R1 alone has the lower mean RMSLE (0.1040 against
0.1060 for B50 on folds 1-4; 0.1169 against 0.1187 over five folds). We kept B50 because R1 is the half whose design was partly
chosen with test-period sales and because the preset rule chose B50. On ordinary days in fold 2, R1 is 0.0089 worse than the
audited blend (0.0103 in the first scoring). B50 beats the audited blend on all five folds (all rows), and improves ordinary days
on 4 of 5 folds (fold 2: -0.0026 like for like).

## Mean development RMSLE, folds 1-4 (all rows)

| Model | RMSLE |
|---|---|
| Earlier three-model blend | 0.1250 |
| Audited blend, frozen 26 Nov (trees trained without the last six weeks of origins) | 0.1129 |
| Audited blend, trees retrained on every origin (like for like with R1) | 0.1119 |
| R1 alone | 0.1040 |
| **B50** (with the audited blend retrained like for like) | **0.1060** (5.3% lower than the audited blend, 3.9% on ordinary days; with the limitation above) |

History: B50 was first scored as 0.1057 against 0.1129 (6.3% lower) because the audited trees were trained without the last six
weeks of origins, while R1 used every origin. The like-for-like numbers above replace that comparison; the source files are in
`protocol_check/`. Per fold (audited -> B50, all rows): 1: 0.1326 -> 0.1223; 2: 0.1135 -> 0.1089; 3: 0.1039 -> 0.0985;
4: 0.0974 -> 0.0942; 5: 0.1727 -> 0.1697. On the matched window (9 May-19 Jun, fold 4) the audited blend scores 0.0974 and B50 0.0942.

## What the data analysis does and doesn't support
The midterm found that the promotion lift falls from 60% on Monday to 22% on Friday. In the audited LightGBM models, the hub x
weekday x promotion features carry 46% of the split gain. Both support modelling weekday and promotion together. The error
analysis of `cs02` found that 10 of 168 forecast days carry 28% of the squared error. **These findings didn't lead to B50**,
and we don't claim that they explain its gain.

## The forecast window (20 Jun-31 Jul 2015)
The supplied files have no sales for these dates, but the public source does. This project reports no score for the window.
Because its sales helped choose R1's design, a score there wouldn't be a fair test of B50.

## Saved models and reproducibility
We retrained R1 to save its 12 models. The new B50 forecast matched the first one: the RMS log difference was 1.3e-08, against a
limit of 0.005 set beforehand. `code/model/predict_b50.py` rebuilds the forecast without PyTorch. `final_b50/b50_manifest.json`
lists the SHA-256 of each file. `code/model/b50/` has the R1 code; its `recipe/` folder is an exact copy of the study's code, so
its comments still describe the original study. The training scripts need a server and a GPU. Only `best.py` (settings) and
`extend.py` (test window) change how the recipe runs, and `package_b50.py` saves the models.

### Why we rebuilt B50
The earlier run saved forecasts. The rebuild also saved all 12 R1 models and the inputs needed to run them. A reader can now
reproduce the forecast on a laptop instead of trusting an unexplained prediction file or repeating the server training.

This was a packaging and reproducibility step. We retained the selected recipe and checked that its predictions closely
matched the earlier B50. It adds no evidence of an accuracy gain and does not remove the design-selection limitation above.
`MODEL_EVIDENCE.md` separates the measured improvement from the supporting EDA and the blend's mathematical properties.

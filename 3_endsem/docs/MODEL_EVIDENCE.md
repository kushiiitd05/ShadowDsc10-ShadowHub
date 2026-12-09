# Evidence for the last slide: from the coreset model to the final model

Use this for slide 9 and its questions. Slides 1-8 stay on the coreset study. Slide 9 presents the **final model, the audited
blend** (frozen 26 Nov 2026, `final/`). All its scores are development-fold scores: it was the best of about 125 variants scored
on the same folds, and fold 4 was also a development fold. The B50 comparison that this file used to lead with is now the last
section, labelled exploratory; it is **not** used on slide 9.

## What changed

| Part | Coreset study, Track A | Final forecaster, Track B (the audited blend) |
|---|---|---|
| Purpose | Reduce the cost of fitting a fixed model | Improve forecasting accuracy |
| Model | `cs02` LightGBM; ridge as the second model | `hp17` LightGBM x 3 seeds, blended 0.8 / 0.2 in log space with TabPFN-TS |
| Tree settings | 63 leaves; feature fraction 0.20; min child 80; learning rate 0.05; 1,184 rounds | 255 leaves; feature fraction 0.15; min child 160; L2 24.1; learning rate 0.025; 1,000 rounds |
| Inputs | 342 columns from history and known-ahead information | The same 342 columns for the trees; TabPFN-TS reads each hub's own recent history (365- and 730-day contexts) |
| Averaging | Each sampled summary refits the same model | Three tree seeds averaged in log space, then 0.2 of the TabPFN-TS mix |
| Cost claim | A 50k coreset gives 2.75x end-to-end speed-up in the recorded shared-server run | The final model has not been coreset-ed; no speed-up is claimed |

The comparison measures the whole pipeline. It cannot assign a separate gain to tuned trees, seed averaging or TabPFN-TS.

## What the EDA supports

| Finding | Saved evidence | What it supports |
|---|---|---|
| Promotion lift is about 60% on Monday and 22% on Friday | `1_midterm/results/desc_weekday_lift.csv`: 59.97% and 22.23% across 1,115 hubs | Weekday and promotion interact. Both pipelines already model that interaction; it is not a newly discovered feature |
| Hub x weekday x promotion profiles carry 46.32% of split gain; order rolling windows carry 22.45% | `results/feature_group_importance.csv`, read from the final model's `hp17` trees | Hub-specific patterns and recent demand levels matter to the fitted trees. Split gain is not causal evidence |
| The 115 session-related columns carry 2.53% of split gain | The same feature-group table | Many columns contribute little individually. This supports testing regularization and column sampling; it does not justify deleting those columns, and the pruning experiment failed |
| Ten of 168 development days carry 28% of squared error | `results/experiment_ledger.md`, section D | Check ordinary days as well as event days |

These findings help explain which patterns the models represent and why we checked different day types. They did not select
the `hp17` recipe: that came from a random search scored on the development folds (ledger section C).

## Compare the same dates and rows

For **9 May-19 Jun 2015** (fold 4, Track A's retrospective test window), all rows, 46,830 observations:

| Forecast | RMSLE | Source |
|---|---|---|
| Full Track A `cs02` | 0.1022 | `results/endterm_run1_results.csv`, `lgbm/full` |
| Track A 50k sensitivity coreset, median of five repeats | 0.1070 | Same file, `lgbm/sensitivity`, `m=50000` |
| **Audited blend (final model), as frozen** | **0.0999** | `results/b50_fold_scores.csv`, column `audited`, all rows, fold 4 (0.09985) |
| Audited blend, production-way rescore (trees retrained on every origin) | 0.0974 | `protocol_check/prodprotocol_fold_scores.csv`, all rows, fold 4 |

This compares complete forecasting pipelines on matching dates. It is not a controlled ablation: training recipes differ, and
fold 4 was a development fold. (`FREEZE_AUDIT.md` prints 0.0998 for the same frozen number; the unrounded value is 0.099851.)

For the **mean over development folds 1-4**, use a separate comparison. Each value is an average of four fold RMSLEs, not a
pooled RMSLE:

| Forecast | Mean RMSLE, folds 1-4 | How |
|---|---|---|
| Earlier three-model blend | 0.1250 | ledger section A |
| `cs02`, lr 0.025, 1,000 fixed rounds, 3 seeds (like-for-like baseline) | 0.1170 | ledger section A |
| **Audited blend (final model), as frozen** | **0.1129** | mean of 0.13025, 0.11409, 0.10731, 0.09985 (`results/b50_fold_scores.csv`, `audited`); the number the freeze gate used |
| Audited blend, production-way rescore | 0.1119 | `protocol_check/prodprotocol_mean_f1-4.csv` (0.11188); trees retrained on every origin |

Against the like-for-like baseline the gate gain is +0.0045 on folds 2-4 (each seed +0.0046 to +0.0047), and it still passes with
fold 4 removed (`results/leakage_check_without_fold4.csv`). Do not compare the four-fold 0.1129 directly with the single-window
0.1022.

## Why averaging can help: an exact identity

Let $z=\log(1+y)$. Let $h$ be the three-seed average of the `hp17` log forecasts and $t$ the TabPFN-TS log forecast (the equal
mix of its 365- and 730-day contexts). The final model predicts $b=0.8h+0.2t$ and $\hat y=\exp(b)-1$, with closed days set to 0.
For each observation, expanding the squares gives

$$(0.8h+0.2t-z)^2=0.8\,(h-z)^2+0.2\,(t-z)^2-0.16\,(h-t)^2 .$$

Therefore

$$\mathrm{MSE}_{\text{final}}=0.8\,\mathrm{MSE}_{H}+0.2\,\mathrm{MSE}_{T}-0.16\operatorname{mean}(h-t)^2 .$$

This guarantees no worse squared log error than the **weighted average of the two members' squared errors** on the same rows. It
does not guarantee beating the better member. The disagreement term explains why two forecasts can help when their errors differ.

For fold 2 (as frozen; computed from the saved out-of-fold files):

$$\mathrm{MSE}_{\text{final}}=0.0139870-0.0009699=0.0130171 .$$

Taking square roots gives RMSLE **0.1141**, against **0.1180** for the `hp17` trees alone and **0.1192** for TabPFN-TS alone.
Here the blend beats both members. We do not claim that blending always wins: on fold 1 the blend is 0.0027 worse than `hp17`
alone (`FREEZE_AUDIT.md`, section 3).

To reproduce the identity without fitting a model or writing into the frozen evidence folders, run from `3_endsem/`:

```python
import sys; sys.path.insert(0, "code")
import numpy as np
import freeze_audit as fa

panel, _ = fa.build_panel()
p = panel[panel.fold == 2]
open_ = p.IsOpen.to_numpy() == 1
z = np.log1p(p.ActualOrderVolume.to_numpy(float))
log = lambda cols: np.mean([np.log1p(np.clip(p[c].to_numpy(float), 0, None)) for c in cols], axis=0)
h = np.where(open_, log([f"hp17_{s}" for s in fa.SEEDS]), 0.0)
t = np.where(open_, log(["t365", "t730"]), 0.0)
mse = lambda x: np.mean((x - z) ** 2)
member_mean = 0.8 * mse(h) + 0.2 * mse(t)
disagreement = 0.16 * np.mean((h - t) ** 2)
blend_mse = mse(0.8 * h + 0.2 * t)
print(member_mean, disagreement, blend_mse)
assert np.isclose(blend_mse, member_mean - disagreement, rtol=0, atol=1e-12)
```

## What the packaging establishes

The frozen boosters and their exact input matrix reproduce the final forecast with a maximum log difference of 0.0
(`notebook/02_run_frozen_forecaster.ipynb`). That establishes reproducibility of the saved forecast. It is not another
accuracy result, and a fresh retrain is not bit-identical (RMS log difference 0.0017; `FREEZE_AUDIT.md`, section 4).

---

## Exploratory: B50 and R1 (not the submitted model)

> **Label: design partly chosen using public sales from the forecast window and development folds; not independently
> validated; not the submitted model.** R1's recipe came from an outside study that scored feature comparisons on 20 Jun-31 Jul
> 2015 and used validation windows overlapping fold 4 and other development folds (`B50_PROVENANCE.md`). Nothing in this
> section is a claim of improvement. We keep it so the work is not hidden.

B50 is the equal log-space blend of the audited blend and R1 (six LightGBM models and six embedding networks). Every B50-versus-
audited number below is like for like: the audited trees are retrained on every origin, as R1 is (`../protocol_check/`, 4 Dec 2026).

For **9 May-19 Jun 2015**, all rows: audited blend (production-way rescore) 0.0974, B50 0.0942, R1 alone 0.0932
(`protocol_check/prodprotocol_fold_scores.csv`). For the **mean over folds 1-4**:

$$\overline{\mathrm{RMSLE}}_{A}=0.1118825,\qquad
\overline{\mathrm{RMSLE}}_{B50}=0.1059575,\qquad
\frac{0.1118825-0.1059575}{0.1118825}\times100=5.30\% .$$

These are averages of the four rounded fold scores in `protocol_check/prodprotocol_fold_scores.csv`, `rows=all_rows`, `fold<=4`
(audited 0.13265, 0.11355, 0.10394, 0.09739; B50 0.12229, 0.10890, 0.09848, 0.09416).
`protocol_check/prodprotocol_mean_f1-4.csv` gives 0.11188, 0.10596 and 5.29555% from unrounded scores. On ordinary days the
difference is 3.9%. R1 alone averages 0.1040 over folds 1-4, lower than B50's 0.1060. History: the first scoring compared B50
(mean 0.10573925) with an audited blend whose trees were trained without the last six weeks of origins (mean 0.11287475, the
as-frozen figure above), giving 6.32% (`results/b50_fold_scores.csv`). That compared two training protocols. **We no longer
present either percentage as an improvement.**

The same identity as above holds for B50 with equal weights. With log forecasts $a$ (audited blend) and $r$ (R1):

$$\mathrm{MSE}_{B50}=\tfrac12\mathrm{MSE}_{A}+\tfrac12\mathrm{MSE}_{R1}-\tfrac14\operatorname{mean}(a-r)^2 .$$

For fold 2, like for like (`protocol_check/derived_numbers.json`): $0.0124048408-0.0005457246=0.0118591162$, RMSLE 0.1089,
against 0.1135 for the audited blend and 0.1092 for R1. Across all four folds, R1 alone has a lower mean than B50 (0.1040 vs
0.1060). The like-for-like fold-2 numbers need the audited trees' production dry-run predictions, which are not stored in this
repository (`protocol_check/derived_numbers.py` and `combine.py` rebuild them). The snippet below needs only the saved forecasts
in `artifacts/oof/` and reproduces the identity on the first scoring: on fold 2 it gives 0.0124667740 - 0.0012140005 =
0.0112527735, RMSLE 0.1061.

```python
import numpy as np
import pandas as pd

f = pd.read_csv("artifacts/oof/b50_f1-5.csv.gz")
f = f[f.fold.eq(2)]
z = np.log1p(f.actual.to_numpy())
a = np.log1p(f.audited.to_numpy())
r = np.log1p(f.r1.to_numpy())
member_mean = (np.mean((a-z)**2) + np.mean((r-z)**2)) / 2
disagreement = np.mean((a-r)**2) / 4
blend_mse = np.mean(((a+r)/2-z)**2)
print(member_mean, disagreement, blend_mse)
assert np.isclose(blend_mse, member_mean-disagreement, rtol=0, atol=1e-12)
```

The rebuild of B50 saved all 12 R1 models and made their inference run locally with LightGBM and NumPy. It closely reproduces
the earlier B50 predictions. It establishes reproducibility of that forecast, not an improvement, an independent test, or removal
of the design-selection limitation.

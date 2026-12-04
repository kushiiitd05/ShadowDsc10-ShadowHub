# Evidence for the last slide: from the coreset model to B50

Use this for slide 9 and its questions. Slides 1–8 stay on the coreset study. The measured improvement is real in the saved
development forecasts; its size may be optimistic because test-period sales helped select R1's design. Read
[B50_PROVENANCE.md](B50_PROVENANCE.md) with these numbers. Every B50-versus-audited number below is like for like: the audited
trees are retrained on every origin, as R1 and the final retrain are (`../protocol_check/`, 4 Dec 2026).

## What changed

| Part | Coreset study, Track A | Final forecaster, Track B |
|---|---|---|
| Purpose | Reduce the cost of fitting a fixed model | Improve forecasting accuracy |
| Model | `cs02` LightGBM; ridge as the second model | B50: half audited blend, half R1 |
| Tree settings | 63 leaves; feature fraction 0.20; min child 80; learning rate 0.05; 1,184 rounds | Audited trees: 255 leaves; feature fraction 0.15; min child 160; L2 24.1; learning rate 0.025; 1,000 rounds. R1 has its own 135-feature recipe |
| Inputs | 342 columns from history and known-ahead information | Audited half retains those inputs; R1 supplies a different feature view and learned entity embeddings |
| Averaging | Each sampled summary refits the same model | Audited half: three tree seeds and TabPFN-TS. R1: six tree seeds and six embedding networks |
| Cost claim | A 50k coreset gives 2.75x end-to-end speed-up in the recorded shared-server run | B50 has not been coreset-ed; no B50 speed-up is claimed |

The 135-feature view is not a measured replacement for all 342 columns on its own. Several things changed together, so the
final comparison measures the whole pipeline. It cannot assign a separate gain to embeddings, one feature, or extra seeds.

## What the EDA supports

| Finding | Saved evidence | What it supports |
|---|---|---|
| Promotion lift is about 60% on Monday and 22% on Friday | `1_midterm/results/desc_weekday_lift.csv`: 59.97% and 22.23% across 1,115 hubs | Weekday and promotion interact. Both pipelines already model that interaction; it is not a newly discovered B50 feature |
| Hub × weekday × promotion profiles carry 46.32% of split gain; order rolling windows carry 22.45% | `results/feature_group_importance.csv`, read from the audited `hp17` trees | Hub-specific patterns and recent demand levels matter to the fitted trees. Split gain is not causal evidence |
| The 115 session-related columns carry 2.53% of split gain | The same feature-group table | Many columns contribute little individually. This supports testing regularization and column sampling; it does not justify deleting those columns, and the pruning experiment failed |
| Ten of 168 development days carry 28% of squared error | `results/experiment_ledger.md`, section D | Check ordinary days as well as event days. Like for like, B50's ordinary-day gain is positive on 4 of 5 folds (fold 2: -0.0026), with a mean gain of 0.0045 (`protocol_check/b50_checks_reported_vs_prod.json`). In the first scoring it was positive on all five, mean 0.00527 (`results/b50_checks.json`) |

These findings help explain which patterns the models represent and why we checked different day types. They did not select
R1's recipe. Its design came from the separate Rossmann study, as the provenance record explains.

## Compare the same dates and rows

For **9 May–19 Jun 2015**, all rows, 46,830 observations:

| Forecast | RMSLE | Source |
|---|---|---|
| Full Track A `cs02` | 0.1022 | `results/endterm_run1_results.csv`, `lgbm/full` |
| Track A 50k sensitivity coreset, median of five repeats | 0.1070 | Same file, `lgbm/sensitivity`, `m=50000` |
| Audited blend, trees retrained on every origin | 0.0974 | `protocol_check/prodprotocol_fold_scores.csv`, all rows, fold 4 |
| B50 | 0.0942 | Same row |

This compares complete forecasting pipelines on matching dates. It is not a controlled ablation: training recipes differ,
and fold 4 participated in development. R1's design also has the provenance limitation above. History: the first scoring gave
0.0999 and 0.0951 on this window, with audited trees trained without the last six weeks of origins
(`results/b50_fold_scores.csv`).

For the **macro average over development folds 1–4**, use a separate comparison:

$$\overline{\mathrm{RMSLE}}_{A}=0.1118825,\qquad
\overline{\mathrm{RMSLE}}_{B50}=0.1059575.$$

$$\frac{0.1118825-0.1059575}{0.1118825}\times100=5.30\%.$$

These are averages of four RMSLE values, not a pooled RMSLE. The two means are the averages of the four rounded fold scores
in `protocol_check/prodprotocol_fold_scores.csv`, `rows=all_rows`, `fold<=4` (audited 0.13265, 0.11355, 0.10394, 0.09739; B50
0.12229, 0.10890, 0.09848, 0.09416). `protocol_check/prodprotocol_mean_f1-4.csv` gives 0.11188 and 0.10596 and a gain of
5.29555% from unrounded scores, so we quote 0.1119, 0.1060 and **5.3%**. On ordinary days the gain is 3.9%. Do not compare the
four-fold 0.1060 directly with the single-window 0.1022.

History: the first scoring compared B50 (mean 0.10573925) with an audited blend whose trees were trained without the last six
weeks of origins (mean 0.11287475), giving 6.32% (`results/b50_fold_scores.csv`). That compared two training protocols; it is
kept here only as history. R1 alone averages 0.1040 over folds 1-4, lower than B50's 0.1060.

## Why averaging can help: an exact identity

Let $z=\log(1+y)$, with log forecasts $a$ from the audited blend and $r$ from R1. B50 predicts

$$b=\tfrac12a+\tfrac12r,\qquad \hat y_{B50}=\exp(b)-1.$$

For each observation, expanding the squares gives

$$\left(\frac{a+r}{2}-z\right)^2
=\frac{(a-z)^2+(r-z)^2}{2}-\frac{(a-r)^2}{4}.$$

Therefore

$$\mathrm{MSE}_{B50}=\tfrac12\mathrm{MSE}_{A}+\tfrac12\mathrm{MSE}_{R1}
-\tfrac14\operatorname{mean}(a-r)^2.$$

This guarantees no worse squared log error than the **average of the two members' squared errors** on the same rows. It does
not guarantee beating the better member. The disagreement term explains why two forecasts can help when their errors differ.

For fold 2, like for like (`protocol_check/derived_numbers.json`):

$$\mathrm{MSE}_{B50}=0.0124048408-0.0005457246=0.0118591162.$$

Taking square roots gives RMSLE **0.1089**, versus **0.1135** for the audited blend and **0.1092** for R1. Here B50 beats both.
Across all four folds, R1 alone has a lower mean than B50 (0.1040 vs 0.1060); the preset selection rule chose B50 for the
ordinary-day consistency in `protocol_check/b50_checks_reported_vs_prod.json` (R1's ordinary-day gain is higher by 0.0005,
under the 0.0010 rule). We do not claim that equal blending always wins.

The like-for-like fold-2 numbers need the audited trees' production dry-run predictions, which are not stored in this repository
(`protocol_check/derived_numbers.py` and `combine.py` rebuild them from the dry-run outputs). The snippet below needs only the
saved forecasts in `artifacts/oof/`, so it reproduces the identity on the **first scoring** (purged audited trees): on fold 2 it
gives 0.0124667740 - 0.0012140005 = 0.0112527735, RMSLE 0.1061. The algebra is the same.

To reproduce the identity without fitting a model or writing into the frozen evidence folders, run from `3_endsem/`:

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

## What the rebuild establishes

The rebuild saved all 12 R1 models and made their inference run locally with LightGBM and NumPy. It closely reproduces the
earlier B50 predictions. It establishes reproducibility of the chosen forecast, not another improvement, an independent test,
or removal of the design-selection limitation.

# Evidence for the last slide: from the coreset model to B50

Use this for slide 9 and its questions. Slides 1–8 stay on the coreset study. The measured improvement is real in the saved
development forecasts; its size may be optimistic because test-period sales helped select R1's design. Read
[B50_PROVENANCE.md](B50_PROVENANCE.md) with these numbers.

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
| Ten of 168 development days carry 28% of squared error | `results/experiment_ledger.md`, section D | Check ordinary days as well as event days. B50's ordinary-day gain is positive on all five folds, with a mean gain of 0.00527 (`results/b50_checks.json`) |

These findings help explain which patterns the models represent and why we checked different day types. They did not select
R1's recipe. Its design came from the separate Rossmann study, as the provenance record explains.

## Compare the same dates and rows

For **9 May–19 Jun 2015**, all rows, 46,830 observations:

| Forecast | RMSLE | Source |
|---|---|---|
| Full Track A `cs02` | 0.1022 | `results/endterm_run1_results.csv`, `lgbm/full` |
| Track A 50k sensitivity coreset, median of five repeats | 0.1070 | Same file, `lgbm/sensitivity`, `m=50000` |
| Audited blend | 0.0999 | `results/b50_fold_scores.csv`, all rows, fold 4 |
| B50 | 0.0951 | Same row |

This compares complete forecasting pipelines on matching dates. It is not a controlled ablation: training recipes differ,
and fold 4 participated in development. R1's design also has the provenance limitation above.

For the **macro average over development folds 1–4**, use a separate comparison:

$$\overline{\mathrm{RMSLE}}_{A}=0.11287475,\qquad
\overline{\mathrm{RMSLE}}_{B50}=0.10573925.$$

$$\frac{0.11287475-0.10573925}{0.11287475}\times100=6.32\%.$$

These are averages of four RMSLE values, not a pooled RMSLE. Do not compare the four-fold 0.1057 directly with the single-window
0.1022. The source is `results/b50_fold_scores.csv`, `rows=all_rows`, `fold<=4`.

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

For fold 2, recomputed from `artifacts/oof/b50_f1-5.csv.gz`:

$$\mathrm{MSE}_{B50}=0.0124667740-0.0012140005=0.0112527735.$$

Taking square roots gives RMSLE **0.1061**, versus **0.1141** for the audited blend and **0.1092** for R1. Here B50 beats both.
Across all four folds, R1 alone has a lower mean than B50; the preset selection rule chose B50 for the ordinary-day consistency
reported in `results/b50_checks.json`. We do not claim that equal blending always wins.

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

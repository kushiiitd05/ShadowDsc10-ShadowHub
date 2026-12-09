# End-term presentation brief: 7 minutes, 9 slides, 3 minutes of questions

Everything a slide needs is here: the claim (the slide title), the figure file, the on-slide text, the notation, what to say,
why we made each choice, and where the number comes from. **Every number comes from `results/` or `report/main.pdf`; do not add
numbers that are not there.** Figures are in `figures/` (PNG for slides, PDF for print).

## 0. Read this first: the confusions we cleared

1. **Two tracks and the models.**
   - **Track A (the course rubric, slides 1-8):** the model $x^\*$ is LightGBM recipe `cs02` (63 leaves, feature fraction 0.2,
     row bagging 0.85, min child 80, learning rate 0.05, 1184 rounds). The second model is ridge. Every uniform,
     hub-stratified and coreset summary is fitted with exactly these settings.
   - **Track B (the forecaster we submit, slide 9):** the **audited blend**, frozen on 26 Nov 2026. Its forecast for
     20 Jun-31 Jul 2015 is `final/submission_final.csv`.
     - `hp17` (the same LightGBM, tuned: 255 leaves, feature fraction 0.15, min child 160, L2 24.1, learning rate 0.025,
       1000 rounds) x 3 seeds, blended 0.8 / 0.2 in log space with TabPFN-TS.
   - **Exploratory, not submitted (backup slide B2 only):** **R1** (six LightGBM models and six embedding networks, from our own
     study of the public Rossmann data) and **B50**, the equal log blend of the audited blend and R1. R1's design was partly
     chosen using public sales from the forecast window and development folds, so B50 is not independently validated. It was our
     final forecaster until 6 Dec 2026; `docs/METHODOLOGY_FIXES.md` says why that changed.
2. **In the audited blend, the weights are 0.8 and 0.2, in log space.** 0.8 is the LightGBM average (3 seeds, about 0.267
   each). 0.2 is TabPFN-TS, which is itself an equal log mix of a **365-day** and a **730-day** history window, so 0.10 each.
   The windows are 365 and 730 days, not 360, 720 or 740.
3. **"The test window" means two things.**
   - Track A's **retrospective test window** is 9 May-19 Jun 2015 (46,830 rows). It is labelled, and every rubric score comes
     from it. It was earlier development fold 4, so we do not call it an untouched test set.
   - The **forecast window** is 20 Jun-31 Jul 2015. The supplied files have no sales for it, and we report no score.
   - Never present a score for the forecast window, and never compare with any outside score.
4. **Why is the retrospective test window also development fold 4?**
   - No test-window label entered a Track A fit, sampling probability, column choice, number of rounds or ridge lambda: those
     used training-only data.
   - Fold-4 *scores* were part of earlier recipe decisions. So we re-took those decisions with fold 4 removed
     (`code/leakage_check.py`, `results/leakage_check_without_fold4.csv`, ledger section E), and **none changes**.
   - We still call 0.1022 a development-fold result, not an untouched holdout.
   - Track A compares sampling methods under one fixed model: the coreset and uniform use an identical model.
   - We replicated the whole experiment on an untouched autumn-2014 window (test labels 4 Oct-14 Nov 2014, 0 days of overlap with
     any development fold or holdout; plan and 24 criteria committed before scoring). **It partly replicates:** 20 of 24
     criteria pass, 5 of 7 headline criteria. The coreset's closeness to the full model, S, slopes, columns and speed-up replicate.
     Its accuracy edge over uniform does not at 25k and 50k (+0.0005, +0.0008; fold 4: -0.0024, -0.0032), uniform at 100k beats
     the 50k coreset, and ridge is far more sensitive to the method (lambda fell to 0.0001). See `docs/TRACKA_REPLICATION_RESULTS.md`.
5. **Why is B50 not the final model?**
   - Models were never trained on sales from the period they're scored on.
   - But sales from 20 Jun-31 Jul 2015 and from our development folds helped choose R1's design in our Rossmann study. We found
     this after scoring, and retraining R1 on project data cannot remove it.
   - So B50's gain is not independently validated, and we do not present it as an improvement. The audited blend's decisions used
     only the project's folds, and it was frozen two days before that study began.
6. **Why is the final model not coreset-ed?**
   - TabPFN-TS is pretrained and reads each hub's history at prediction time. It has no training loss F, no fitted x* and
     no rows to weight, so sensitivities do not exist for it.
   - The rubric's same-model rule would also mean refitting the whole blend for 5 repeats x 7 sizes x 3 methods.
   - The `hp17` part alone could be coreset-ed at several hours of server time. The rubric does not need it.
   - The coresets stay on `cs02` and ridge.
7. **Is the notebook needed?** The rubric asks for slides and plots, so the notebooks are supporting material.
   - `notebook/01_endterm_results.ipynb` rebuilds every table and figure.
   - `notebook/02_run_frozen_forecaster.ipynb` loads the frozen models and rebuilds the final forecast exactly, in about 10 s.
   - `notebook/03_run_b50_forecaster.ipynb` rebuilds the exploratory B50 forecast, without PyTorch.
   - All three clone the repository themselves on Colab or a fresh machine.
8. **Is TabPFN-TS allowed?** Not verified. It is a pretrained model, and the course rules are unclear on that. Kush asks the
   instructor; until then, say it plainly if asked.

## 1. Flow and timing (420 s)

| # | Rubric slot | Slide title (the claim) | Time |
|---|---|---|---|
| 1 | Data and problem | 1,115 hubs, 42 days ahead, one fixed time split | 50 s |
| 2 | Model | LightGBM is our x\*: 36% lower RMSLE than ridge, using known-ahead and history features | 50 s |
| 3 | Sampling + Plot 1 | On fold 4 the coreset beats uniform from 5k to 200k rows (replication: not at 25k and 50k) | 50 s |
| 4 | Time + speed-up | 50k coreset rows: 2.75x faster end to end, build included | 45 s |
| 5 | Coreset 1/3 | How the coreset is built: 5 rough models, sensitivities, S = 2.47 | 50 s |
| 6 | Coreset 2/3 | Plots 3-5: the coreset model stays closer to x\* | 50 s |
| 7 | Coreset 3/3 | Ridge checks the theory; where sampling does not help | 35 s |
| 8 | Conclusion | A 50k coreset: +0.0048 RMSLE, 59.7 s to 21.6 s; the edge over uniform is mixed on replication | 45 s |
| 9 | Beyond the rubric | The final forecaster is the audited blend: tuned trees plus TabPFN-TS | 45 s |

**Where slide 9 goes.** It goes after the conclusion.
- Slides 1-8 follow the rubric order exactly, with the conclusion as the last rubric slide.
- Slide 9 is clearly marked "beyond the rubric".
- Putting it earlier would mix up x\* (Track A) and the submitted model (Track B), which is the confusion section 0 removes.

If the team prefers to end on the conclusion, move slide 9 into the backup slides and say one line about it on slide 8.

Backup slides, shown only if asked:
- **B1** Fold-4 check table (every decision re-taken without the retrospective test window).
- **B2** Exploratory, not submitted: B50 fold by fold, and why it is not the final model (`docs/B50_PROVENANCE.md`).
- **B3** What we tried (experiment ledger: what we kept, what failed and why).
- Optional extras if the team builds them: the gate figure and TabPFN-TS grid, ridge Plots 3-5, the Optuna plateau and finalists.

The built deck has the backup slides B1-B4 only.

## 2. Notation used on every slide

| Symbol | Meaning |
|---|---|
| $y_{h,t}$, $\hat y_{h,t}$ | actual and predicted orders of hub $h$ on day $t$ |
| $o$, $t=o+k$, $k=1..42$ | forecast origin and horizon |
| $f_i(x)=(\log(1+\hat y_i)-\log(1+y_i))^2$ | loss of training row $i$ under model $x$ |
| $F(P,w,x)=\sum_i w_i f_i(x)$ | weighted training loss; opt $=F(P,w,x^\*)$ |
| RMSLE $=\sqrt{\tfrac1N\sum_i f_i}$ | the metric (RMSE on the log scale) |
| $\tilde x_1..\tilde x_5$ | rough models (LightGBM on uniform samples of n/50 rows, 5 seeds); $\alpha_t=F(P,w,\tilde x_t)/\text{opt}$ |
| $s_i=\max_t[f_i(\tilde x_t)/F(P,w,\tilde x_t)+1/n]$ | sensitivity of row $i$; $S=\sum_i s_i$ |
| $p_i=s_i/S$, $w_i=1/(m\,p_i)$ | sampling probability and weight; $y^\*$ = model trained on the weighted coreset |
| $m$ | summary size (rows kept) |

## 3. Slide by slide

### Slide 1 - Data and problem
- **Title:** 1,115 hubs, 42 days ahead, one fixed time split.
- **Visual:** `figures/fig_pipeline.png`, cropped to the left half and Track A, or shown whole if it stays readable.
- **On the slide:**
  - Shadow Hub data: 1,115 hubs, daily orders, 1 Jan 2013-19 Jun 2015.
  - After encoding: 1,133,640 training rows x 342 columns = 387.7 M cells.
  - Split, fixed once: train = labels up to 27 Mar 2015 (the 27 Mar origin, labels 28 Mar-8 May, is a training-only holdout for rounds and ridge's lambda); retrospective test window = 9 May-19 Jun 2015 (46,830 rows; fold 4, earlier a development fold).
  - Problem: predict $\log(1+y_{h,o+k})$ for $k=1..42$; metric RMSLE.
- **Say:**
  - "Each row is one hub on one future day, seen from a forecast origin."
  - "Features use history up to the origin only, plus flags the business knows in advance: open days, promotions, holidays."
  - "We split once by time and never move the split."
  - "The test window is a retrospective one: it was also one of our development folds. We re-took every model decision that used it, without it, and none changed. The coreset rounds, ridge lambda and sensitivities used training data only."
- **Why:**
  - Log target: volumes are skewed and errors are relative.
  - Time split: the task is forecasting, so a random split would leak the future.
  - Closed days are kept as 0, which inflates R², so we read RMSLE.
- **Source:** `report` section 1; `results/leakage_check_without_fold4.csv`.

### Slide 2 - Model
- **Title:** LightGBM is our x\*: 36% lower RMSLE than ridge.
- **Visual:** a table on the left, `figures/fig_feature_groups.png` on the right.
- **On the slide:**

  | Full model, test split | RMSLE | excl. open-0 | R² (log) | fit |
  |---|---|---|---|---|
  | LightGBM x\* | **0.1022** | 0.0932 | 0.9992 | 59.7 s |
  | Ridge | 0.1592 | 0.1539 | 0.9980 | 4.3 s |

- **Say:**
  - "Demand depends on interactions (weekday by promotion by hub format), and trees learn them without hand-made products."
  - "Ridge is our second model because coreset theory is exact for it, so it checks our implementation."
  - "Our midterm EDA found that promotion lift drops from 60% on Monday to 22% on Friday. That fits how much these trees use weekday and promotion together."
  - "On the right, which features the trees use: the hub-by-weekday-by-promotion profile carries 46% of the split gain, recent rolling levels 22%, the promotion calendar 8%. The 115 session columns add only 2.5%."
- **Why these features:**
  - Every column is known at the origin.
  - The data says a hub's day is mostly "this hub, this weekday, with or without a promotion", scaled by its recent level.
  - That is also why 40 well-chosen columns already score 0.1102 (slide 3).
- **Caveat to say if asked:**
  - Gain is not causal, and correlated columns share credit.
  - The importance is read from the frozen `hp17` boosters, which use the same 342 columns.
- **Source:** `results/endterm_run1_results.csv`, `results/feature_group_importance.csv`.

### Slide 3 - Sampling or sketching + Plot 1
- **Title:** On fold 4 the coreset beats uniform from 5k to 200k rows.
- **Visual:**
  - `figures/fig_plot1_rows.png`, LightGBM panel large.
  - Small inset: `figures/fig_plot1_columns.png`.
- **On the slide:**
  - **What:** rows (columns held at all 342). Methods: uniform (baseline), hub-stratified, sensitivity coreset.
  - **Sizes:** m = 2k, 5k, 10k, 25k, 50k, 100k, 200k; 5 repeats each; median with min-max band; dotted line = full model.
  - At 50k (fold 4): coreset 0.1070, uniform 0.1102, full 0.1022.
  - Replication card: the coreset was below uniform at 5k, 10k, 100k, 200k but not at 25k and 50k (+0.0008 at 50k).
  - Columns (rows held at 200k): 40 importance-chosen columns 0.1102 vs 40 random 0.1770.
- **Say:**
  - "We sample rows with probability proportional to a sensitivity: rows that cheap models fit badly (event days, hubs after a gap, promotion jumps) are drawn more often and down-weighted."
  - "That suits this data, because the error sits on few days: the 10 worst of 168 forecast days carry 28% of the squared error."
  - "At 2k rows it ties: a tree with min child 80 cannot use the weights at that size."
  - "We repeated this on an untouched autumn-2014 window. The coreset was below uniform at 5k, 10k, 100k and 200k but not at 25k and 50k, so the edge over uniform is small and depends on the window."
- **Why not a Gaussian sketch:** trees split on original columns, so projections do not apply. Columns are chosen by importance on training rows only.
- **Source:** report Table 2 and Table 4; `results/endterm_run1_results.csv`; `results/trackA_replication_2014autumn/`.

### Slide 4 - Time
- **Title:** 50k coreset rows: 2.75x faster end to end, build included.
- **Visual:** `figures/fig_plot2_time.png` (LightGBM panel) + the speed-up table.

  | m | T_build | T_train | RMSLE | speed-up | uniform |
  |---|---|---|---|---|---|
  | 10k | 10.2 s | 7.4 s | 0.1170 | 3.25x | 8.09x |
  | 25k | 10.2 | 9.5 | 0.1108 | 3.05x | 6.28x |
  | **50k** | 10.2 | 11.4 | **0.1070** | **2.75x** | 5.18x |
  | 100k | 10.2 | 14.0 | 0.1058 | 2.45x | 4.39x |
  | 200k | 10.2 | 21.8 | 0.1045 | 1.85x | 1.63x |

- **Say:**
  - "Speed-up = T_full / (T_build + T_train), with T_full = 59.7 s."
  - "Uniform has no build, so it is faster. On fold 4 it needed 100k-200k rows to match the coreset at 50k; on the replication window it did not: uniform at 100k beat the 50k coreset."
- **Replication:** 50k coreset 4.24x faster than the full fit (uniform 8.29x); the full fit took 64.1 s.
- **Limit, say it:** the timings come from a shared, busy server. An exclusive rerun is planned for 1-2 Dec. If it is done, replace these numbers and this sentence.
- **Source:** `results/endterm_run1_speedup.csv`.

### Slide 5 - Coreset 1/3: construction
- **Title:** How the coreset is built: 5 rough models, sensitivities, S = 2.47.
- **Visual:** the formula box + `figures/fig_hist_sensitivity.png` (log x-axis).
- **On the slide:**
  - $s_i=\max_{t}[f_i(\tilde x_t)/F(P,w,\tilde x_t)+1/n]$, with $n$ = 1,133,640 and no clusters, so $|G_{i,t}|=n$.
  - $p_i=s_i/S$, $w_i=1/(m\,p_i)$.
  - $S$ = 2.47 (LightGBM), 2.12 (ridge). Largest roughness $\alpha_{max}$ = 2.45 (LightGBM), 1.01 (ridge). Replication: $S$ = 2.50-2.53 and 2.24-2.26.
- **Say:**
  - "Five cheap LightGBMs on uniform samples of n/50 = 22,672 rows give five rough answers."
  - "Each row's sensitivity is its worst share of the loss across them, plus 1/n so every row stays reachable."
  - "Because we divide by the sum of losses, S must lie between 2 and 6, and a unit test enforces that."
  - "The histogram shows a long tail: a few rows are up to about 250 times more important than uniform (287 times on the replication window)."
- **Why:** this is the rubric's recipe. For trees there is no epsilon-guarantee, so we call it sensitivity-motivated importance sampling.
- **Source:** `results/endterm_run1_slopes_and_S.txt`.

### Slide 6 - Coreset 2/3: Plots 3, 4, 5 (LightGBM)
- **Title:** The coreset closes the training gap faster and its model stays closer to x\*.
- **Visual:** `figures/fig_plot345_lgbm.png`.
- **On the slide:**
  - **Plot 3** (train gap $F(P,w,y^\*)/opt-1$): coreset 0.373 vs uniform 0.557 at 50k.
  - **Plot 4** (test gap $|F(P_{test},w,y^\*)/F(P,w,x^\*)-1|$): 1.38 vs 1.52 at 50k; floor 1.17.
  - **Plot 5** (relative L2 distance of test predictions): 0.0049 vs 0.0056 at 50k.
  - **Slopes** (log-log): Plot 3 -0.59 vs -0.48; Plot 5 -0.19; ratio Plot 5/Plot 3 = 0.33.
- **Say:**
  - "Plot 4 does not go to zero, because its denominator is x\*'s training loss: the full model itself has a ratio of 1.17. Both methods approach that floor, and the coreset approaches it faster."
  - "Trees have no parameters to compare, so Plot 5 uses the test-prediction vector, as the rubric allows."
  - "This part replicated on the untouched window: the coreset is better on Plots 3 and 5 at all seven sizes."
- **Source:** report section 5; `results/endterm_run1_results.csv`.

### Slide 7 - Coreset 3/3: ridge checks the theory; honest negatives
- **Title:** Where theory is exact, it matches; where sampling does not pay, we say so.
- **Visual:** `figures/fig_plot345_ridge.png` (small) + three bullets.
- **On the slide:**
  - Ridge: slope ratio Plot 5/Plot 3 = 0.66 (replication 0.46) against about 0.5 predicted (a loss gap epsilon gives a parameter gap of sqrt(epsilon)).
  - Ridge: on fold 4 test error the same for every method (0.159-0.166), and the build (18.6 s) is slower than the full fit (4.3 s). **No saving.** On the replication ridge was erratic (lambda fell to 0.0001; medians 0.140-0.255 against 0.1493), so we do not say sampling barely matters for ridge.
  - LightGBM at 2k rows: coreset ties uniform.
- **Say:** "This is the check that our implementation is right, and the honest limit: for a cheap convex model the build costs more than the full fit, and on the replication the ridge result was erratic."
- **Source:** report section 5.

### Slide 8 - Conclusion
- **Title:** A 50k coreset: +0.0048 RMSLE, 2.75x faster than the full fit.
- **On the slide** (four readouts):

  | Metric | Full model | Coreset at m = 50k | Change |
  |---|---|---|---|
  | Test RMSLE | 0.1022 | 0.1070 | +0.0048 |
  | R² (log) | 0.9992 | above 0.998 | |
  | End-to-end time | 59.7 s | 21.6 s | 2.75x faster |

  - vs uniform at 50k: **0.0032** better on fold 4; **+0.0008** (not better) on the replication.
  - Fold 4: uniform needed 2-4x as many rows to match the coreset. Replication: no such gap.
  - Line on the slide: "Replicated on an untouched autumn-2014 window: the tracking-the-full-model results hold; the accuracy edge over uniform is mixed (see B4)." 
- **Say:**
  - "4.4% of the rows, a third of the time, and the error rises by 0.0048."
  - "On fold 4 uniform at the same size was faster but 0.0032 worse. On an untouched autumn-2014 window it was not worse: the coreset's edge over uniform is small and depends on the window."
  - "For ridge we would not sample at all."
- **Source:** report section 10.

### Slide 9 - Beyond the rubric: our final forecaster, the audited blend
- **Title:** Beyond the rubric: our final forecaster is the audited blend.
- **Layout:** the equation and weight bar on the left, the matched-window table on the right, one amber limits card. Use the short
  development-results footer below. Keep the mathematical derivation, validation history and full settings in the supporting notes.
- **On the slide:**

  | Model | RMSLE, 9 May-19 Jun | Mean RMSLE, folds 1-4 |
  |---|---|---|
  | Track A, full `cs02` | 0.1022 | — |
  | Track A, 50k coreset | 0.1070 | — |
  | **Final: audited blend, as frozen** | **0.0999** | **0.1129** |
  | Same, trees retrained on every origin | 0.0974 | 0.1119 |

  - Supporting EDA: promotion lift **60% Monday / 22% Friday**; hub × weekday × promotion profiles carry **46% of split gain**.
  - $z=0.8\,\bar z_{\mathrm{hp17}}+0.2\,z_{\mathrm{TabPFN\text{-}TS}}$, where $z=\log(1+\hat y)$, $\bar z$ is the three-seed average and TabPFN-TS is an equal log mix of 365- and 730-day contexts; closed days = 0.
  - **Amber card:** Development results. The recipe was the best of about 125 variants scored on these folds, and 9 May-19 Jun is also development fold 4 (report §6).
  - **Small footer:** Development results; methods and validation: report §6.
- **Say (about 45 s):**

  "The coreset study kept one model fixed. This is the forecaster we submit. It averages, in log space, three tuned LightGBM
  seeds with TabPFN-TS, a pretrained model that reads each hub's recent history; the weights are 0.8 and 0.2. Our EDA supports
  weekday–promotion interactions, which the trees already represent. On the same May-to-June window its RMSLE is 0.0999,
  against 0.1022 for the full coreset-study model, and its mean over four development folds is 0.1129. These are development
  results: we picked this recipe among about 125 variants on the same folds, and May-to-June is also a development fold. We
  report no score for the forecast window."

- **How to read the table:** first score column = the same 46,830 dates and rows; second = a macro average over four windows.
  Compare within a column. The 50k score is the median of five repeats. These compare whole pipelines, not isolated changes.
  The last row retrains the audited trees on every origin (the production way); 0.1129 is the number the freeze gate used.
- **If asked why the blend helps:** with log forecasts $h$ (trees) and $t$ (TabPFN-TS) and target $z$,
  $\mathrm{MSE}=0.8\,\mathrm{MSE}_H+0.2\,\mathrm{MSE}_T-0.16\operatorname{mean}(h-t)^2$.
  On fold 2: $0.0139870-0.0009699=0.0130171$, giving RMSLE 0.1141, below the trees alone (0.1180) and TabPFN-TS alone (0.1192).
  Averaging need not beat the better member: on fold 1 the blend is 0.0027 worse than the trees alone.
- **If asked what the EDA proves:** it supports the patterns represented by the model. It does not establish that EDA selected
  the recipe, which came from a random search, or that any one feature caused the gain.
- **If asked for fold scores** (final model, as frozen):

  | Fold | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | RMSLE | 0.1302 | 0.1141 | 0.1073 | 0.0999 | 0.1737 |

  Fold 5 (summer 2014, 935 hubs) is the season-matched diagnostic. Folds 1, 4 and 5 are confirmation diagnostics, not untouched
  test sets.

- **Why not coreset it:** section 0, point 6.
- **Source:** `results/endterm_run1_results.csv`, `results/b50_fold_scores.csv` (column `audited`), `results/audit_fold_scores.csv`,
  `results/feature_group_importance.csv`, `../1_midterm/results/desc_weekday_lift.csv`, `docs/MODEL_EVIDENCE.md`. The production-way
  numbers come from `protocol_check/prodprotocol_fold_scores.csv` and `protocol_check/prodprotocol_mean_f1-4.csv`.

### Backup slides (built in the deck)
- **B1, fold-4 check:** the table of decisions with and without fold 4 (`results/leakage_check_without_fold4.csv`). Say: "the
  window is retrospective; no decision changes; it does not cover R1."
- **B2, exploratory, not submitted: B50.** Amber label: R1's design was partly chosen using public sales from the forecast
  window and development folds; not independently validated; not the submitted model. Fold-by-fold table (audited, R1, B50, like
  for like). Say: "we built B50 as a research check, found the selection problem, and did not submit it; we do not present
  5.3% as an improvement."
- **B3, what we tried:** the ledger summary.
- **B4, replication on an untouched window: partly replicates.** The coreset-minus-uniform figure for both windows (LightGBM and
  ridge), "20 of 24 criteria, 5 of 7 headline", a Replicated card and a Did-not-replicate card. Say the straight answer from the
  question sheet.

## 4. Question sheet (answers are in the report, section 8, and section 0 above)

| Question | Short answer |
|---|---|
| Why sensitivity sampling for trees? | No guarantee exists. Rows that rough models fit badly are the ones a small uniform sample misses. The coreset does fit the full model more closely (Plots 3 and 5, both windows); its test-RMSLE edge over uniform is small and window-dependent. |
| Why ridge? | The theory is exact for it, so it checks the code: the slope ratio is 0.66 (0.46 on the replication) against 0.5 predicted. |
| Noise floor? | 0.0012 seed-to-seed on the 3-fold mean; the gate is twice that. Separately, weighted LightGBM refits are not bit-repeatable (up to 0.00065 RMSLE on one fit), about the size of the replication's 25k and 50k gaps. |
| Is fold 4 a clean test? | No. It is a retrospective test window: earlier a development fold. Every decision that used it was re-taken without it and none changed (ledger section E), and Track A's rounds, ridge lambda, sensitivities and column choice used training data only. We report 0.1022 as a development-fold number. |
| Did the coreset result replicate? | Partly. On an untouched autumn-2014 window 20 of 24 pre-registered criteria and 5 of 7 headline criteria pass. The structure replicates: the coreset is closer to the full model at all seven sizes (Plots 3 and 5), S is 2.50-2.53, all eight slopes are negative, importance columns beat random, and the 50k coreset is 5.6% above the full model and 4.24x faster. The headline accuracy claim does not: the coreset was not better than uniform at 25k and 50k (+0.0005, +0.0008), uniform at 100k beat the 50k coreset, and ridge was erratic. We revised the report to say the coreset's accuracy edge is small and window-dependent. |
| Which model is submitted? | The audited blend: `hp17` x 3 seeds + TabPFN-TS at 0.2, frozen 26 Nov (`final/submission_final.csv`). We report no score for the forecast window. |
| Did you use the test data? | Not to train any model. Track A's test window is a retrospective one (it was also a development fold) and we re-took every decision without it. For the final model, every decision used only our own folds. |
| What about B50? | It is exploratory research, not submitted. R1's design was partly chosen with public sales from the forecast window and from our development folds, so its scores are not independently validated. We keep it, labelled, and do not present 5.3% as an improvement. |
| Where did R1 come from? | Our own study of the public Rossmann data, the source of this dataset. We retrained the recipe on our project files, which cannot remove the selection effect. |
| Did the EDA lead to the final model? | No. It supports modelling weekday and promotion together, but the `hp17` recipe came from a random search on the development folds. |
| Why 0.8 and 0.2? | The weight 0.2 was the middle of {0.1, 0.2, 0.3} on folds 2-4; the curve is flat (0.0031-0.0034), and 0.3 adds only 0.0010 (below the 0.0012 noise). |
| Why is the final model's gain "only" 0.0045? | It is nearly twice the gate (0.0024) and passes on every seed and without fold 4, but it is a small gain from the best of about 125 variants, so some of it is selection luck. We say so. |
| Can we compare 0.1022 and 0.1129? | No: one is a single-window result, the other a four-window average. On the same May-to-June window, compare 0.1022 with the final model's 0.0999. These are development results from different pipelines. |
| Is TabPFN-TS allowed? | Not verified. It is a pretrained model; Kush is asking the instructor. |
| Is this state of the art? | We don't claim that. These are our own development scores, not a fair comparison with other work. |
| Why not coreset the submitted blend? | TabPFN-TS has no training loss or rows to weight. The rubric needs one trainable model refitted on every summary. |
| Why these features? | Hub x weekday x promotion profile 46% of gain, rolling levels 22%. All are known at the origin. |
| Why not tune more? | 80 Optuna trials gave +0.0004, a third of the noise; the 5 finalists gave +0.0001 to +0.0007. |
| Why is Plot 4 above 1? | Its denominator is x\*'s training loss; the full model's own ratio is 1.17. |
| Do timings hold? | They come from a shared server. Ratios are stable; the exclusive rerun is pending. |

## 5. Do not say or show
- No competition-platform names, leaderboard or "public" scores, rankings, "state of the art", or "beat the winner".
  - Our numbers are development-fold and retrospective-test-window RMSLE.
  - They are not comparable to anything outside this project.
- Do not present B50's 5.3% (or 6.3%) as an improvement, and do not call B50 the submitted or final model. B50 appears only on
  backup slide B2, labelled exploratory.
- Label the final model's scores as development results and cite report section 6. Do not call any of them an independent test.
- You may name Rossmann as the data source and where R1's recipe came from. Don't give any scores from that study.
- Do not say the coreset "beats uniform at every size" or "needs fewer rows than uniform", or that sampling barely matters for ridge:
  the replication did not support those statements.
- Never call 0.1022 "unseen", "untouched" or "a clean holdout", and never give a score for the 20 Jun-31 Jul window.
- No server names, IP addresses, key paths or personal names other than the group list.

## 6. Slide style
- The title is the claim, as a sentence. Use one figure per slide and at most three bullets.
- Put the source file in small grey text at the bottom.
- Colours match the figures and the report (IIIT-Delhi palette): IIIT-Delhi teal for our method (logo teal #3FADA8; deep teal #1F8A84 for lines and text), grey for uniform or the baseline, amber for limits and losses.
- The built deck lives in `3_endsem/slides/` (`DSC10_endterm.pptx` and `.pdf`) once it is built; review it against this brief.
- Numbers on slides use the same rounding as the report: 4 decimals for RMSLE, 2 for speed-ups.

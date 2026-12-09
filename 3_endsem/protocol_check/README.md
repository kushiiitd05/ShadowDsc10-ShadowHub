# Like-for-like check of B50 vs the audited blend (4 Dec 2026)

> **Status, 9 Dec 2026: exploratory.** The audited blend is the final model; B50 and R1 are exploratory research, not the
> submitted model, because R1's design was partly chosen using public sales from the forecast window and development folds
> (`../docs/B50_PROVENANCE.md`, `../docs/METHODOLOGY_FIXES.md`). This check stays as a record. The audited blend's production-way
> rescore (0.1119, against 0.1129 as frozen) is the part that still describes the final model; B50's 5.3% is not independently
> validated and is not presented as an improvement. The sentences below are the original 4 Dec text.

**Why.** The audited blend's development forecasts (`artifacts/oof/hp17_fix1000_*`) came from training that purged the
last ~6 weeks of origins, as an early-stopping holdout, even with fixed rounds. R1, and the real audited retrain in
`final/`, use every origin up to the forecast origin. So the reported B50-vs-audited gain compared two training protocols.

**What we did.**
- Reran the audited trees the production way on folds 1–5 × 3 seeds, with the frozen
  `g8_final/final_retrain.py --dry-run-fold N`, same recipe hp17.
- Blended them with the same TabPFN-TS mix (0.2).
- Rescored B50.
- Nothing was tuned, and no weight or rule was changed.

**Result** (`prodprotocol_mean_f1-4.csv`, `prodprotocol_fold_scores.csv`). Mean RMSLE on folds 1–4:

| Rows | Audited, reported → like-for-like | B50, reported → with like-for-like audited | B50 gain over audited |
|---|---|---|---|
| All rows | 0.1129 → 0.1119 | 0.1057 → 0.1060 | **6.3% → 5.3%** |
| Ordinary days | 0.1025 → 0.1029 | 0.0977 → 0.0989 | 4.6% → 3.9% |
| Excluding open-zero rows | 0.1069 → 0.1059 | 0.0992 → 0.0995 | 7.2% → 6.1% |

- B50 still passes all six of its checks under the like-for-like protocol (`b50_checks_reported_vs_prod.json`).
- B50 is still preferred to R1: R1's ordinary-day gain beats B50's by only 0.0005, under the 0.0010 rule.
- Changes:
  - On fold 2's ordinary days, B50 is now 0.0026 worse than the audited blend.
  - Ordinary days improve in 4 of 5 folds, not 5.
- The "reported" rows reproduce `results/b50_checks.json` exactly, which confirms the rescore.

**Fold 1.** The production-trained trees are worse there: 0.1302 vs 0.1275 for hp17. Fold 1 gains no new origins (the
2014-H2 gap), and its three seeds spread from 0.1295 to 0.1347. So this is seed noise, not a protocol effect.

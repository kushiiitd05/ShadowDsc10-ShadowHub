# Production-protocol rescore of the audited arm (written before running, 2026-12-04)

Why: the dev-fold OOF for hp17/cs02 purged the last ~6 weeks of training origins (early-stopping holdout),
while R1 and the final audited retrain use every origin up to the fold origin. This reruns the audited trees the
production way so that B50 vs audited is compared like for like. This is a correction, not a design choice: nothing is
tuned and fold 4 is not used for any decision.

How: frozen script shadowhub_exp/improve/g8_final/final_retrain.py (sha256 886cf55b..., same as FREEZE_COMMAND),
recipe hp17, seeds 20260807/08/09, --dry-run-fold N for N = 1..5, no external blend inside the script.
Then audited_prod = expm1(0.8 * mean_seeds log1p(hp17) + 0.2 * log1p(TabPFN-TS mix)) with closed days = 0, using the
same TabPFN-TS mix OOF the audited blend used (artifacts/oof), and B50_prod = expm1(0.5 log1p(audited_prod) + 0.5 log1p(R1)).
Report: per-fold RMSLE (all rows, excl. open-zero, ordinary days) for purged vs production audited, and B50's gain under each.
No model, weight or rule is changed on the basis of these numbers.

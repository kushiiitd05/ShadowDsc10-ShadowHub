# Which file says what

## `3_endsem/` (end-term submission, start here)
| Path | What it's for |
|---|---|
| `README.md` | The models, main results, limits and folder map |
| `report/main.pdf` | End-term report (the final model is the audited blend; B50 is in Appendix A, labelled exploratory) |
| `docs/METHODOLOGY_FIXES.md` | Change log of the 6-9 Dec 2026 fixes: B50 demoted to exploratory research, Track A's test window relabelled as retrospective |
| `docs/TRACKA_REPLICATION_PREREG.md`, `docs/TRACKA_REPLICATION_RESULTS.md` | Pre-registration and results of the Track A replication on an untouched autumn-2014 window (partly replicates; every criterion listed) |
| `docs/B50_PROVENANCE.md` | Status change (B50 is exploratory, not the submitted model), then the original record of how B50 was built |
| `docs/PRESENTATION_BRIEF.md` | Nine-slide plan, script and question sheet |
| `docs/MODEL_EVIDENCE.md` | What changed from the coreset model to the final model (the audited blend), with supporting EDA and blend mathematics; the B50 comparison is a labelled exploratory section |
| `docs/FINAL_CHECKLIST.md` | Packaging checks, remaining team tasks and a message to share with teammates |
| `docs/TEAM_HANDOVER.md` | What's done, what changed and what's left |
| `docs/FREEZE_AUDIT.md` | Audit of the audited blend, which is the final model |
| `docs/REPRODUCIBILITY.md` | How to rebuild the results |
| `docs/RESEARCH_REPORT.md` | How we built the audited blend |
| `notebook/01_endterm_results.ipynb` | Rebuilds the tables and figures; its section 9 recalculates the exploratory B50 scores |
| `notebook/02_run_frozen_forecaster.ipynb` | Rebuilds the final forecast (the audited blend), exactly |
| `notebook/03_run_b50_forecaster.ipynb` | Rebuilds the exploratory B50 forecast (not the submitted model) |
| `final/` | **The final model:** the audited blend's models and forecast (`final/submission_final.csv`) |
| `final_b50/` | Exploratory: B50 forecast, R1's 12 models and their inputs. Not the submitted model |
| `protocol_check/` | Exploratory: like-for-like rescore of B50 vs the audited blend (4 Dec 2026): scores, checks, derived numbers, logs |
| `slides/` | The end-term deck (`DSC10_endterm.pptx` and `.pdf`) once built |
| `results/`, `artifacts/`, `figures/` | Scores, saved forecasts and charts; `results/trackA_replication_2014autumn/` and `figures/trackA_rep_*` hold the replication |

## `1_midterm/` (midterm submission)
| Path | What it's for |
|---|---|
| `README.md` | How to reproduce the work, file hashes, data cleaning and flagged rows |
| `report/main.tex`, `main.pdf` | Midterm report |
| `analysis/`, `tests/` | Analysis code and unit tests |
| `results/`, `figures/` | Tables and charts for the report |
| `data/raw/` | The four raw files |
| `docs/analysis_plan_r1.md` | Analysis choices made before running the tests |
| `docs/member_contributions.csv` | Contribution notes |
| `reference/` | Course guidelines and LaTeX template |

## `2_future_work_progress/` (earlier work)
| Path | What it's for |
|---|---|
| `kaggle_modelling/README.md`, `JOURNEY.md`, `SUMMARY.md` | Guide, history and summary of the earlier models |
| `midterm_v0_archive/` | First version of the midterm report and its scripts |

Paths such as `src/...` in the `kaggle_modelling/` docs start from that folder.

# Which file says what

## `3_endsem/` (end-term submission, start here)
| Path | What it's for |
|---|---|
| `README.md` | The models, main results, limits and folder map |
| `report/main.pdf` | End-term report |
| `docs/B50_PROVENANCE.md` | How the final forecaster (B50) was built, and why its gains may be optimistic |
| `docs/PRESENTATION_BRIEF.md` | Nine-slide plan, script and question sheet |
| `docs/MODEL_EVIDENCE.md` | What changed from the coreset model to B50, with supporting EDA, matched comparisons and blend mathematics |
| `docs/FINAL_CHECKLIST.md` | Packaging checks, remaining team tasks and a message to share with teammates |
| `docs/TEAM_HANDOVER.md` | What's done, what changed and what's left |
| `docs/FREEZE_AUDIT.md` | Audit of the audited blend, which is half of B50 |
| `docs/REPRODUCIBILITY.md` | How to rebuild the results |
| `docs/RESEARCH_REPORT.md` | How we built the audited blend |
| `notebook/01_endterm_results.ipynb` | Rebuilds the tables and figures, and recalculates the B50 scores |
| `notebook/02_run_frozen_forecaster.ipynb` | Rebuilds the audited blend's forecast |
| `notebook/03_run_b50_forecaster.ipynb` | Rebuilds the final B50 forecast |
| `final_b50/` | Final B50 forecast, R1's 12 models and their inputs |
| `protocol_check/` | Like-for-like rescore of B50 vs the audited blend (4 Dec 2026): scores, checks, derived numbers, logs |
| `slides/` | The end-term deck (`DSC10_endterm.pptx` and `.pdf`) once built |
| `final/` | The audited blend's models and forecast |
| `results/`, `artifacts/`, `figures/` | Scores, saved forecasts and charts |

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

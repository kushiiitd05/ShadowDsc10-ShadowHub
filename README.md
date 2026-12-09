# ShadowDsc10-ShadowHub

This is the course project of group DSC 10 for Data Science (CSE558) at IIIT-Delhi. We use the Shadow Hub dataset: daily orders
for 1,115 hubs from 2013 to 2015. The midterm report identifies its source as the public Rossmann Store Sales data.

**Start with the end-term work in [`3_endsem/`](3_endsem/).** [`docs/INDEX.md`](docs/INDEX.md) explains what each file is for.

| Folder | What's in it | Status |
|---|---|---|
| [`3_endsem/`](3_endsem/) | **End-term submission:** the coreset study (`cs02` and ridge), the final forecaster (the audited blend), report, three notebooks, code, results and presentation brief | Due 8 Dec 2026; presentations 9-10 Dec. Four members still need to confirm their contributions |
| [`1_midterm/`](1_midterm/) | Midterm submission: raw data, analysis, four hypothesis tests and the report. It has no forecasting model | Due date was 27 Oct 2026 |
| [`2_future_work_progress/`](2_future_work_progress/) | Earlier modelling work and its data (`kaggle_modelling/`), and the first version of the midterm report (`midterm_v0_archive/`) | Kept for reference |

**The final model is the audited blend,** frozen on 26 Nov 2026: three LightGBM seeds (`hp17`) blended 0.8 / 0.2 in log space with
TabPFN-TS. Its forecast for 20 Jun-31 Jul 2015 is
[`3_endsem/final/submission_final.csv`](3_endsem/final/submission_final.csv). Its mean development RMSLE on folds 1-4 is
**0.1129 as frozen** (0.1119 when its trees are retrained on every origin, the production way). We report no score for the
forecast window.

**B50 and R1 are exploratory research, not the submitted model.** R1's design was partly chosen using public sales from the
forecast window and from the development folds, so B50's scores are not independently validated and we do not present them as an
improvement. They stay in the repository with their code and models; read
[`3_endsem/docs/B50_PROVENANCE.md`](3_endsem/docs/B50_PROVENANCE.md) before quoting any of them. What changed and why is in
[`3_endsem/docs/METHODOLOGY_FIXES.md`](3_endsem/docs/METHODOLOGY_FIXES.md).

For the final checks and the work still assigned to the team, see
[`3_endsem/docs/FINAL_CHECKLIST.md`](3_endsem/docs/FINAL_CHECKLIST.md).

The midterm report links to the `cse558-midterm-2026` branch. Don't rewrite or delete it.

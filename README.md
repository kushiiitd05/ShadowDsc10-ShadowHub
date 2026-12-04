# ShadowDsc10-ShadowHub

This is the course project of group DSC 10 for Data Science (CSE558) at IIIT-Delhi. We use the Shadow Hub dataset: daily orders
for 1,115 hubs from 2013 to 2015. The midterm report identifies its source as the public Rossmann Store Sales data.

**Start with the end-term work in [`3_endsem/`](3_endsem/).** [`docs/INDEX.md`](docs/INDEX.md) explains what each file is for.

| Folder | What's in it | Status |
|---|---|---|
| [`3_endsem/`](3_endsem/) | **End-term submission:** the coreset study (`cs02` and ridge), the final forecaster (B50), report, three notebooks, code, results and presentation brief | Due 8 Dec 2026; presentations 9-10 Dec. Four members still need to confirm their contributions |
| [`1_midterm/`](1_midterm/) | Midterm submission: raw data, analysis, four hypothesis tests and the report. It has no forecasting model | Due date was 27 Oct 2026 |
| [`2_future_work_progress/`](2_future_work_progress/) | Earlier modelling work and its data (`kaggle_modelling/`), and the first version of the midterm report (`midterm_v0_archive/`) | Kept for reference |

**Before quoting a B50 result,** read [`3_endsem/docs/B50_PROVENANCE.md`](3_endsem/docs/B50_PROVENANCE.md). Sales from the test
periods helped choose part of its design, so its gains may be optimistic. Compared like for like with the audited blend (both
trained on every origin), B50's mean RMSLE on development folds 1-4 is 0.1060 against 0.1119, 5.3% lower
([`3_endsem/protocol_check/`](3_endsem/protocol_check/)).

B50's saved-model rebuild is complete: its 12 R1 models reproduce the forecast locally, without retraining. This packages the
chosen recipe; it does not establish a new accuracy result. For the final checks and the work still assigned to the team, see
[`3_endsem/docs/FINAL_CHECKLIST.md`](3_endsem/docs/FINAL_CHECKLIST.md).

The midterm report links to the `cse558-midterm-2026` branch. Don't rewrite or delete it.

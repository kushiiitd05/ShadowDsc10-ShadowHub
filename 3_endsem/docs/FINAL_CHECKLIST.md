# DSC10: final package and remaining team work

Status checked 30 Nov 2026, updated 4 Dec 2026 and again 9 Dec 2026. The model experiments and saved-model packaging are finished.
The remaining tasks already listed in [TEAM_HANDOVER.md](TEAM_HANDOVER.md) stay with their existing owners; this update does not
take over the deck or invent anyone's contributions.

**9 Dec 2026 change: the final model is the audited blend (`final/`, forecast `final/submission_final.csv`).** B50 and R1 are
exploratory research and are not the submitted model, because R1's design was partly chosen using public sales from the forecast
window and development folds. Track A's test window is now called a *retrospective test window*. Read
[METHODOLOGY_FIXES.md](METHODOLOGY_FIXES.md) for what changed and why. Tick-boxes below that mention B50 describe exploratory
work.

## Completed technical checks

- [x] The final model (the audited blend) reproduces its forecast exactly from the saved boosters and input matrix (`final/`, notebook 2).
- [x] Exploratory: B50's 12 R1 models and their inference inputs are saved in `final_b50/`.
- [x] Local inference reproduces the saved forecasts without PyTorch or server access.
- [x] The final forecast `final/submission_final.csv` has 46,830 unique IDs in test-file order, finite nonnegative predictions, and zero for all 6,548 closed rows (`final/freeze_checks.json`). The exploratory B50 file passes the same checks.
- [x] The B50 manifest's 27 file hashes match.
- [x] All 131 distinct existing tests passed across the verification runs. Two study-management tests needed the declared Optuna dependency, installed temporarily for verification.
- [x] The three notebooks contain executed code cells and no saved error outputs. Documentation edits preserve those code cells and outputs.
- [x] The report, reading guides and slide brief explain the same two tracks and the purpose of the rebuild.
- [x] Exploratory: like-for-like check of B50 vs the audited blend (audited trees retrained on every origin, 5 folds x 3 seeds), done by the server session on 4 Dec: audited 0.1119 (production-way rescore of the final model; 0.1129 as frozen), B50 0.1060 (`protocol_check/`). B50's scores are not independently validated and are not quoted as an improvement.
- [x] 9 Dec: B50 removed from the primary results (report, slides, notebooks, docs); the audited blend is the final model; Track A's test window relabelled as a retrospective test window (`METHODOLOGY_FIXES.md`).
- [x] Text fixes applied on 4 Dec across the report and docs (branch `exp/dec04-improve`): the Track A training cutoff is 27 Mar 2015 (the 27 Mar origin is a training-only holdout), the B50 numbers were made like for like, the R1-alone wording was corrected, the Rossmann-study window overlap with fold 4 is stated, platform wording is removed and the wording scan is extended (`protocol_check/PROPOSED_TEXT_FIXES.md`, items 1-5).

The checksum list is refreshed with the documentation package. Verify it from `3_endsem/` with
`shasum -a 256 -c MANIFEST.sha256`. Technical checks establish that the files work and match; they do not settle course
permission or make the development scores independent.

## The final slide

Slides 1-8 present the coreset study with `cs02` and ridge. Slide 9 alone presents the final model, the audited blend. Use
[PRESENTATION_BRIEF.md](PRESENTATION_BRIEF.md) for the slide and script, and [MODEL_EVIDENCE.md](MODEL_EVIDENCE.md) for the EDA,
matched-window comparison and mathematics. Use the footer "Development results; methods and validation: report section 6."
B50 is a backup slide (B2) labelled exploratory; it is not on slide 9 and is not the submitted model.

## Left to the existing owners

- [ ] Review the deck built in `3_endsem/slides/` (`DSC10_endterm.pptx` and `.pdf`) against the brief: numbers, wording, and the IIIT-Delhi palette.
- [ ] Four members confirm their own contribution descriptions in the report header.
- [ ] Kush completes the planned 1-2 Dec exclusive-server timing rerun, or retains the shared-server timing qualification.
- [ ] Kush asks the instructor whether TabPFN-TS (a pretrained model) is allowed, and checks the official rubric. Not verified; the final model uses it.
- [ ] The team reads `METHODOLOGY_FIXES.md` and `B50_PROVENANCE.md` and confirms the final model is the audited blend.
- [x] Track A's pre-registered replication on an untouched autumn-2014 window is done and in the report, slides (B4), brief, notebook 1 (section 6b) and `METHODOLOGY_FIXES.md`. It partly replicates (20 of 24 criteria, 5 of 7 headline); the report's Track A claims were revised to match.
- [ ] The team rehearses the seven-minute talk and completes the final submission.
- [ ] Refresh `MANIFEST.sha256` after both fix branches are merged: the 9 Dec edits to the figures, report and docs make the current list stale (`shasum -a 256 -c MANIFEST.sha256` reports mismatches).

After contribution or timing edits, rebuild the affected report/figures, refresh the checksum list and recheck the package.
No new model search is required by this handover.

## Message to teammates

The DSC10 model package and documentation are ready for your remaining work. Please use `3_endsem/` and start with
`docs/METHODOLOGY_FIXES.md`, `docs/TEAM_HANDOVER.md` and `docs/PRESENTATION_BRIEF.md`.

**Two changes since the last message.** (1) The final model is now the audited blend, frozen on 26 Nov: its development
RMSLE is 0.1129 on folds 1-4 (0.1119 when its trees are retrained on every origin). B50 and R1 are kept as exploratory
research only, because R1's design was partly chosen using public sales from the forecast window; do not quote B50's 5.3%.
(2) Track A's test window (9 May-19 Jun) is called a retrospective test window: it was also a development fold, and every
decision that used it was re-taken without it with no change.

Keep slides 1-8 on the coreset study (`cs02` and ridge). Slide 9 covers the final model, with B50 only as a labelled backup
slide. Please review the deck in `slides/` and send your own contribution description for the report. The remaining timing
check, course clarification and rehearsal are still listed in the handover. Please leave the frozen model and evidence folders
unchanged.

# DSC10: final package and remaining team work

Status checked 30 Nov 2026, updated 4 Dec 2026. The model experiments and saved-model packaging are finished. The remaining tasks already listed
in [TEAM_HANDOVER.md](TEAM_HANDOVER.md) stay with their existing owners; this update does not take over the deck or invent
anyone's contributions.

## Completed technical checks

- [x] B50's 12 R1 models and their inference inputs are saved in `final_b50/`.
- [x] Local inference reproduces the saved forecasts without PyTorch or server access.
- [x] The forecast has 46,830 unique IDs in test-file order, finite nonnegative predictions, and zero for all 6,548 closed rows.
- [x] The B50 manifest's 27 file hashes match.
- [x] All 131 distinct existing tests passed across the verification runs. Two study-management tests needed the declared Optuna dependency, installed temporarily for verification.
- [x] The three notebooks contain executed code cells and no saved error outputs. Documentation edits preserve those code cells and outputs.
- [x] The report, reading guides and slide brief explain the same two tracks and the purpose of the rebuild.
- [x] Like-for-like check of B50 vs the audited blend (audited trees retrained on every origin, 5 folds x 3 seeds), done by the server session on 4 Dec: audited 0.1119, B50 0.1060, gain 5.3% (3.9% on ordinary days); B50 still passes every check and is still chosen over R1 (`protocol_check/`). The first scoring (0.1129 -> 0.1057, 6.3%) compared two training protocols.
- [x] Text fixes applied on 4 Dec across the report and docs (branch `exp/dec04-improve`): the Track A training cutoff is 27 Mar 2015 (the 27 Mar origin is a training-only holdout), the B50 numbers are like for like, the R1-alone wording is corrected, the Rossmann-study window overlap with fold 4 is stated, platform wording is removed and the wording scan is extended (`protocol_check/PROPOSED_TEXT_FIXES.md`, items 1-5).

The checksum list is refreshed with the documentation package. Verify it from `3_endsem/` with
`shasum -a 256 -c MANIFEST.sha256`. Technical checks establish that the files work and match; they do not settle course
permission or make the development scores independent.

## The final slide

Slides 1–8 present the coreset study with `cs02` and ridge. Slide 9 alone presents B50. Use
[PRESENTATION_BRIEF.md](PRESENTATION_BRIEF.md) for the slide and script, and [MODEL_EVIDENCE.md](MODEL_EVIDENCE.md) for the EDA,
matched-window comparison and mathematics. Use the footer "Development results; methods and validation: report §6."
The main slide and spoken script focus on what changed, the measured scores and the supporting evidence; the full validation
record stays in the report and provenance document.

## Left to the existing owners

- [ ] Review the deck built in `3_endsem/slides/` (`DSC10_endterm.pptx` and `.pdf`) against the brief: numbers, wording, and the IIIT-Delhi palette.
- [ ] Four members confirm their own contribution descriptions in the report header.
- [ ] Kush completes the planned 1–2 Dec exclusive-server timing rerun, or retains the shared-server timing qualification.
- [ ] Kush resolves the existing course question about pretrained TabPFN-TS and checks the official rubric.
- [ ] The team reads B50's provenance and confirms its submission choice with that limitation.
- [ ] The team rehearses the seven-minute talk and completes the final submission by 8 Dec.
- [ ] Refresh `MANIFEST.sha256` before submission: the 4 Dec edits to the figures, report and docs make the current list stale (`shasum -a 256 -c MANIFEST.sha256` reports mismatches).

After contribution or timing edits, rebuild the affected report/figures, refresh the checksum list and recheck the package.
No new model search is required by this handover.

## Message to teammates

The DSC10 model package and documentation are ready for your remaining work. Please use `3_endsem/` and start with
`docs/TEAM_HANDOVER.md` and `docs/PRESENTATION_BRIEF.md`.

Keep slides 1–8 on the coreset study (`cs02` and ridge). Slide 9 covers the final forecaster, B50: the development-fold average
falls from 0.1119 for the audited blend to 0.1060, about 5.3% (both trained on every origin, like for like; it was first scored as 0.1129 -> 0.1057, 6.3%, with different training protocols). Label these as development results and include the report §6 methods reference.
`docs/MODEL_EVIDENCE.md` has the supporting EDA, matching-window numbers and blend equation for questions.

The B50 rebuild saved the trained models so the forecast can be reproduced locally. It does not change the coreset study.
Please review the deck in `slides/` and send your own contribution description for the report. The remaining timing check, course
clarification and rehearsal are still listed in the handover. Please leave the frozen model and evidence folders unchanged.

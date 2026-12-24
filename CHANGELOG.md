# Changelog

## v1.4.1 (2026-12-24)

- Correction: the rod electrodes of the disconnection test (`results/e01/`) are 3 mm in diameter, not 2 mm. No computation used this value; all results are unchanged.

## v1.4.0 (2026-12-23)

- Correction: the phantom component of the uncertainty budget of the score difference now uses *n* - 1 within levels; the expanded uncertainty is 0.17 instead of 0.15. The score difference and the conclusion do not change.
- Added `results/w18/`, three scripts and their plan: uncertainty budget of the location effect in millimeters, sensitivity to 1 mm position shifts, descriptors at a fixed number of lost electrodes, error against distance in tank diameters, and Figs. 1 to 3 of the article.
- README: file table updated to the current figures and tables.
- README: statement on AI support and approval by the authors; the meaning of "Director" in the records is explained.
- `EAG_REV3_R_reviewer_checks`: note that refers to this statement.

## v1.3.0 (2026-12-22)

- Added the per-case scores of all network configurations (`results/rev3/EAG_REV3_C_eval/scores/`), which v1.2.0 contained only as aggregates.
- Added the input files of the reconstruction gallery.
- Added `results/w16/`: localization medians and shares, and the uncertainty budget with the jackknife standard error for the calibration component (replaces `EAG_W13_gum`).
- README: glossary of internal labels, table that links each figure and table to its file, corrected title and citation version.
- Added `results/e01/`, script 75 and its plan: physical electrode disconnection versus channel removal in the 16-electrode tank (exploratory).
- Added `prereg/W9_EXTRA_PLAN.md`, which was missing from v1.2.0.
- `SHA256SUMS.txt` now refers to the files as stored in Git; earlier lists hashed many text files with Windows line endings.

## v1.2.0 (2026-12-17)

- Added REV3 and W9–W13 scripts and results, including 16-electrode analyses and GUM budget.
- Added new checkpoints and updated README and CITATION.

## v1.1.0 (2026-11)

- Added REV1 analyses: OED/statistics, LC/PA baselines, classical mask reference, parity, evaluation and fault detector.
- Added REV2 analyses: gain decomposition, inference-time normalisation, GA/GACA training and GT v2/v3 statistics.
- Corrected KTC2023 dataset link to Zenodo v3 (corrected ground truth); v1.0.0 mistakenly linked v2.
- Clarified that the sealed protocol was pre-specified and SHA-256 hash-locked, not registered in a public registry.
- Updated augmentation wording to contact/gain perturbation and added post hoc gain-mismatch interpretation.
- Added four checkpoints: LC, PA, GA and GACA (seed 42).
- Raw datasets, third-party KTC code and intermediate checkpoints remain excluded.

## v1.0.0

- Initial public release of the electrode-availability EIT code, selected results, reproduction metadata and model assets.

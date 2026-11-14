# RULES — EIT_EAG (read before any task)
1. 01_data_real/ is READ-ONLY. Never write there.
2. KTC EvaluationData/ and EvaluationData_full/ (21 phantoms) and their GroundTruths are SEALED until 06_prereg/ is locked.
3. Every run writes only to 04_runs/<RUN_NAME>/. Abort if the folder exists.
4. Each script in 03_scripts/ is self-contained (no imports from other project versions). Only 03_scripts/ktc_vendor/ (unchanged KTC code) may be imported.
5. Record every run in RUN_REGISTRY.md and every reported number in NUMBER_TRACE.md.
6. Do not claim or build: GN-image refinement as main input, support/magnitude decoupling, per-case/per-system weight adaptation, fine-tuning on labelled real phantoms, topology priors (see 00_docs/boundary/).
10. REAL01 scope: only cases 01-22 are test cases (GT in 01_data_real/REAL01_TBD/_debug_manual_gt/case_01..case_22). Cases 23-35 are excluded (no GT): never evaluate or use for selection.
4b. `03_scripts/ktc_vendor_matlab/` (unchanged KTC MATLAB code) may be added to the MATLAB path.
7. Metrics only in Python via KTCScoring.scoringFunction.
8. MATLAB saves use -v7.
9. Covariates for H2 analyses always include k and N_valid.


11. **KTC pixel-frame convention (S01 director-approved, 2026-10-21):** On the 256 x 256 official reconstruction grid, `x = -0.115 + (col + 0.5) * (0.23 / 256)` metres and `y = +0.115 - (row + 0.5) * (0.23 / 256)` metres. Row 0 is physical +y (top); column 0 is physical -x (left). Use the official vendor `interpolateRecoToPixGrid` convention; do not flip or rotate reconstructions or ground truth to improve scores. Director confirmed GT/reconstruction alignment for all four training phantoms in S01.
12. Never run Deep Research (or any web/literature research tool) unless Tuan or the Director explicitly asks for it in that task. Internal operations (scripts, paths, SHAs, protocols) are defined only by the files in this project.

13. Crash / HARD_STOP from code or input-parsing errors: Tuan sends the traceback directly to the coding chatbot for a fix (no Director round-trip). The Director is consulted only for results, scientific HARD_STOPs (identity, gate, data-integrity failures with unknown cause) or any change to frozen artefacts, preregistered rules or expected values. Every fix is logged as a new script version (never overwrite a script that produced results).

14. Training seeds (Tuan, 2026-11-13): train a single seed (42) only, for this project and all later work. No additional seeds unless Tuan asks. Seed variance is stated as a limitation, not estimated.
15. Real-data voltage calibration (revised 2026-11-13, Tuan decision after X2-R2): a calibration step is always applied before inference on real data. For EIT_EAG it is R1 = global affine rescale in z-space to simulation-train statistics (leave-one-case-out on dev/calibration cases; frozen parameters for sealed tests). Per-channel rescale-to-sim-moments was tested (D1b on KTC, X2-R2 on 16-el) and lowered accuracy; it is not used in EIT_EAG and is mentioned in one supplementary sentence only. Methods: one sentence describing R1 as preprocessing, not a contribution.

16. Paper writing and figures: follow 00_docs/rules/EIT_EAG_WRITING_FIGURE_RULES.md (from Tuan P21 rules, 2026-11-13): no AI-style wording, no we/our/us, contributions as one paragraph, post hoc analyses as paragraph or typed table, IEEE figure style (grey-scale readable markers/line styles, 3.5/7.16 in, Arial 7.5-8.5 pt, SVG+PDF+PNG 600 dpi + CSV, overlap and CI-clipping checks). Captions and claims are written by the Director only.

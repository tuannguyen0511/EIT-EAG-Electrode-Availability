# DIRECTOR REV2 PLAN (2026-11-18) - experiments required by the internal TIM review
Skills read: ponytail, karpathy-guidelines, ieee-experiment (router, stance, workflow, ablation, statistical, real-world, overclaimed-results, planning).
Decision: YES, new experiments are required before the manuscript is changed. They are the minimum set that closes the review's highest-risk proof gaps; text-only items wait for these results.

| Claim in paper | Review gap | Run | Evidence produced |
|---|---|---|---|
| Augmentation corrects a contact drift (II-D, III-C) | P0-03: shift is multiplicative on all channels | REV2-A | per-phantom g vs contact beta on 25 phantoms; dose-response |
| Augmentation is needed for real data | P0-03 alternative: gain normalisation | REV2-B | existing networks with gain normalisation (3 seeds) |
| Contact structure, not generic perturbation, gives the gain | P0-03 control (b) | REV2-C | GA and GA+CA arms (seed 42) |
| Non-inferiority with margin 0.05 is meaningful | P1-01 | REV2-D 2,4 | all-background reference, margin sensitivity |
| Scores and leaderboard context are correct | P0-02 | REV2-D 1,3 | GT version provenance, v2 rescoring |
| L1 P3 failure explanation | P1-07 | REV2-D 2 | class-wise SSIM |
| Benefit of augmentation vs best no-aug model | P1-08 | REV2-D 5 | pilot 2x2 |
| H2 beyond N_valid | P1-03 | REV2-D 6 | spline base model, Freedman-Lane, matched pairs |
| G3 location effect | P1-04 | REV2-D 7 | with/without M121 (Director check: k=8 range 0.117 -> 0.052) |
| CIs and uncertainty | P1-09, P0-04 | REV2-D 8,9 | BCa CIs, per-phantom x seed table (Type A components) |
| Speed comparison | P2-12 | REV2-D 10 | classical with precomputed matrix |
Not planned (decision pending, Tuan): physical electrode disconnection and controlled conductivity change on the lab tank (Phase C, TIM scope P0-04).
Seeds: REV2-C uses seed 42 only (Rule 14); REV2-B uses the existing 3 seeds.
Gain range for GA fixed from physics (+-10 %), not from sealed observations.

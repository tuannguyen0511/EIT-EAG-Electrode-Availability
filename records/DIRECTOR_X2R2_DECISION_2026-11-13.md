# DIRECTOR DECISION — X2-R2 (16-electrode, final) — 2026-11-13
Report c8fa1786…6636, provenance 8ba3196d…b6f1, evaluator ccb7f92c…3ea0 (verified by executor; PC audit PASS).

## Result
Per-channel leave-one-case-out calibration + T6 **lowered** Dice relative to R1-global + T6 on both datasets and both arms
(203 masks: REAL01 B16 0.488 → 0.360, REAL02 0.615 → 0.597; full data REAL01 0.656 → 0.474, REAL02 0.750 → 0.662), and moved both networks
below classical on both datasets. Moment alignment improved (REAL02 mean |z| 1.86 → 0.73) while accuracy fell: aligning per-channel moments
on the evaluation cohort removes part of the informative signal (plausible, not demonstrated; REAL01 estimates use 21 cases).

## Decisions
- D1 X2-R2 closed technically; exploratory, seed 42.
- D2 Reported 16-electrode result = **R1-global + T6** (the calibration preregistered as primary in `X2_PREREG_V1.md`):
  REAL01 networks > classical (203 masks +0.058 [0.041, 0.079]; full +0.070 [0.024, 0.121]); REAL02 classical > networks
  (203 masks −0.037 [−0.060, −0.014]; full −0.046 [−0.071, −0.019]). Per-channel variant is not adopted for EIT_EAG.
- D3 G2 PASS; P-X1 and P-X3 not supported by their numeric criteria; P-X2 consistent with "no benefit" (203 masks, R1: pooled +0.001,
  CI includes 0); no equivalence wording.
- D4 Erratum accepted: `P_X2_supported` in CA16 − classical rows = N/A (display bug, `left == 'CA16'` without `right == 'B16'`); numbers valid; frozen files unchanged.
- D5 No further normalisation or model selection on the 101 opened cases.
- Rule 15 is revised (pending Tuan): calibration is always applied; for EIT_EAG the calibration is the global affine rescale to simulation
  statistics (R1), which is the variant supported on both KTC (D1b) and the 16-electrode data.

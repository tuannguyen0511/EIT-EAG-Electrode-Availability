# DIRECTOR DECISION — D2 outcome — 2026-11-03
Verified on disk: report da8da507…ccff4, provenance 182406a2…3f64, `r1_frozen_params.json` 8bfe8e54…78b4, decision.json (candidate B0/R1).
Evaluator versions: R0 b5e8efc5 (preregistered) → R1 8aacbcbd (EXPECTED SHA of 11d corrected only) → R2 4ff39321 (D2a strata: object count
from connected components instead of a fixed {1,2,3} assertion; descriptive only, decision logic unchanged; diff = 2 lines). Accepted (D-14).
Matched sim comparison on the same 200 test IDs (D-13, computed by Director from frozen parquet files): full-data mean B0 0.837, T1 0.833,
T2 0.795, T3 0.793; all-mask mean B0 0.694, T1 0.689, T2 0.659, T3 0.649.

## A. Outcome
**OUTCOME A ACCEPTED. Preregistered candidate = B0 + R1** (28-image mean 0.6178 vs T1 R1 0.6217, Δ 0.0039 ≤ 0.01 → simpler). Not changed.
STOP-DEBUG (D-10) is lifted for the sim-to-real path: a fixed pre-processing (R1) brings B0 above the dev criterion. Dev evidence only.

## B. Scientific reading (reported alongside the candidate, no reselection)
- T1 R1 fixes P4 (0.365 → 0.753; FP class-2 474 → 0 px) and has the best L1 mean (0.810), but it is **lower than B0 R1 on P1–P3**
  (0.747/0.828/0.912 vs 0.818/0.881/0.931) and under masks (L2, L4, L5). Removing contact-sensitive channels trades information for robustness.
  This supports H-z (P4 = contact drift) and motivates an information-preserving alternative: contact-drift augmentation (M0b library).
- Gain augmentation (T2, T3) helps without R1 but does not combine with R1 and worsens P4 (0.13–0.17); sim cost ≈ −0.04. **Dropped.**
- D2a: real ‖x‖ percentiles 96 / 83 / 70 / 30 % → "real inputs in the upper tail" is not supported uniformly; R1 acts on the channel-wise
  spread in z-space, not on the total norm. H-amp is restated as "channel-wise scale mismatch", not "larger amplitude".

## C. Frozen for future real evaluation
B0 `04_runs/EAG_S05_B0_seed42/best.pt` e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1; R1 parameters
`04_runs/EAG_D2_eval/r1_frozen_params.json` 8bfe8e5418090291fe530c4a473fae5edd025938eec5bd6c0270b60003e978b4 (B0: a 0.016634, b 1.359077;
T1: a 0.012813, b 1.264266; all 4 dev phantoms). No recalibration on sealed data, ever.

## D. Sealed evaluation: NOT authorized now
The 21 sealed phantoms are one-shot. B0 is a pilot model (6k samples, one seed). Spending the sealed set now would leave no independent
test for the final model. The sealed test is reserved for the final Phase S recipe under a G4′ prereg written before Phase S results.

## E. Documentation
The D2a strata wording in the report is covered by D-14 here; the report, script and provenance are not modified.

## F. Next
Phase M authorized under `06_prereg/M_PREREG_V1.md` (written now, before any M code).

# DIRECTOR DECISION — X2 (16-electrode), seed-42 run — 2026-11-13
## 1. Status
- **D-21 (deviation):** X2 was preregistered with seeds 42/43/44; only seed 42 was run (reduction decided after B16 seed-42 validation was seen).
  X2 is therefore **exploratory**, not confirmatory. Recorded; artefacts in `04_runs/EAG_X2_*_s42`, `EAG_X2_classical`, `EAG_X2_eval_s42_exploratory` frozen.
- Accepted as integrity-verified exploratory execution (report 4b26825d…0444).

## 2. Reading
- Sim: G2 pass (full-data 0.865, ρ −0.97) for both arms.
- P-X1: within-orbit median 0.0116 / 0.0107 vs threshold 0.01 → **not supported by the rule** (relative condition 0.10–0.11 ≤ 0.2 passes). Near-miss; single seed.
- P-X3: OED_D ΔR² 0.0145 / 0.0139 < 0.05 → **not supported.** Post hoc reading (to be labelled as such): in a rotation-symmetric protocol
  k + N_valid already explain R² 0.91; OED adds little because no electrode has a special role. Consistent with the KTC mechanism (OED mattered
  where protocol roles break symmetry), but this is an interpretation, not a test.
- P-X2: CA16 − B16 pooled −0.003 [−0.005, −0.002] → no benefit, small harm; "no improvement observed", not equivalence.
- Real: classical Dice 0.43 / 0.65 vs networks 0.27 / 0.39 (REAL01 / REAL02).

## 3. Why this is not yet a scientific result
Two signs of a possible pipeline error rather than a generalisation failure:
1. **Frame never verified for the networks.** Registration (X1) compared the EIDORS `calc_slices` reconstruction with real GT. The networks are
   trained on `gt64/gt256` drawn by `renderGT` (row 0 = +y, col 0 = −x on the unit disk), not on the `calc_slices` frame. If the two frames differ
   (flip/rotation, or electrode-1 angle between the KTC-shape coordinates and the EIDORS model), every network prediction is misaligned on real data
   while sim scores stay high — the observed pattern.
2. REAL02: network full-data Dice (0.34) < 203-mask mean (0.39), opposite to classical; suggests an input-scale/normalisation problem.

## 4. Decision
- **D-X2-3 authorised:** read-only diagnostic X2D. Rule: a fix is admissible only if the error is demonstrated **without real labels**
  (simulation-only frame test, label-free input statistics). A demonstrated fix is applied to evaluation only (no retraining, no checkpoint or
  threshold change), and the corrected evaluation is reported next to the frozen one as "X2-R1, corrected after a label-free bug finding".
- D-X2-1, D-X2-2 accepted as worded by the executor, pending X2D.
- D-X2-4 (close Phase X or new prereg) decided after X2D.

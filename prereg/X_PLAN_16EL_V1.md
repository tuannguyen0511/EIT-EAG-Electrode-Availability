# PHASE X — second measurement system (16 electrodes, adjacent protocol) — plan V1, 2026-11-11
Author: Director. Purpose: test whether the EIT_EAG findings generalise beyond the KTC 32-electrode protocol.

## Why this is a strong generality test
The 16-electrode adjacent/adjacent protocol with `no_meas_current` (208 channels) differs from KTC in exactly the properties our
mechanism depends on:
- it is rotation-symmetric (every electrode has the same role; no hubs, no odd/even split) → **prediction P-X1:** masks related by rotation
  score the same; the location effect at fixed k is driven only by the geometric pattern (contiguous vs dispersed), not by protocol roles;
- it never measures on current-carrying electrodes → **prediction P-X2:** contact-drift augmentation gives no or little benefit here
  (its mechanism is absent). A null here strengthens the KTC result instead of weakening it;
- **prediction P-X3:** OED/information descriptors (OED_D) still explain the score beyond k and N_valid (H2 is protocol-general).

## Data
- REAL01 (`01_data_real/REAL01_TBD`): UEF/KIT4 open 2D dataset (Hauptmann et al., 2017), 28 cm tank, 16 electrodes, AD/AD 208 channels;
  **only cases 01–22** (manual GT `_debug_manual_gt/case_XX/gt_mask_64.csv`, binary 64×64); cases 23–35 never used (Rule 10).
- REAL02 (`01_data_real/REAL02_Deng_79`): 79 cases, 210 mm tank, 16 electrodes, AD/AD 208 (EIDORS order, no_meas_current, no_rotate_meas),
  vh_clean / vi_clean, binary GT `gt_mask_64`; materials acrylic 56, metal 11, mixed 12.
- New simulation SIM_16EL_V1 (EIDORS, same shape/contrast generator as the KTC sims).

## Blocks
- **X1 (now):** data audit + registration + 16-el simulation + mask battery + OED + contact library. No training.
- **X2 (after Director review of X1, own prereg):** arms B16 (B0 recipe) and CA16 (contact-drift augmentation) × seeds 42/43/44;
  sim gates; H2 on 16-el; REAL01/REAL02 full data and arbitrary masks with R1 (leave-one-case-out); classical EIDORS one-step GN baseline.
  Metric on real data: binary object Dice and IoU (GT is object vs background); 3-class KTC score as secondary on single-material REAL02 cases.
REAL01/REAL02 have never been used for any EIT_EAG decision; they are test-only. No selection or tuning on them.

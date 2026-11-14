# DIRECTOR REVIEW — A1 mechanism analysis — 2026-11-01
Exploratory. No model, gate or frozen result changed. Verified on disk: report bf756011…5e0f, provenance cb19c2d8…3c47, J.npy eb825cec…89f7.

## 1. Location effect (Parts A–C): H2 is stronger than Block C suggested
- KTC protocol symmetry group = identity only (signed and unsigned). Geometric rotations are never protocol-equivalent (274 rotated pairs in
  different orbits). A rotation-invariant model or analysis is not justified for this protocol.
- Mask-level analysis (168 means, permutation p within k strata, Holm 9), base C(k) + N_valid:
| Target (without M121) | Strongest descriptors (ΔR², LOFO gain) | Not explanatory |
|---|---|---|
| B0 | OED_D (0.108, 0.120); inj_rank (0.040, 0.047) | max_gap (0.000) |
| Classical | log OED_A (0.219, 0.400); max_gap (0.172, 0.329); min_sector_ratio (0.068, 0.129) | eff_rank (LOFO −0.110) |
| B0 − classical | OED_D (0.149, 0.119); eff_rank 1e-3 (0.142, 0.185); max_gap (0.101, 0.105) | N_inj, log OED_A |
- **OED_D now passes ΔR² ≥ 0.05 for B0 without M121** (0.108; LOFO 0.120; p_Holm 0.001). The Block C fragility came from the sample-level
  model weighting; at mask level (the correct unit) it is robust. Still exploratory (descriptor set fixed before A1, but not preregistered as a gate).
- **The two methods fail for different reasons.** Classical is limited by angular coverage (max_gap, sector sensitivity, OED_A); B0 is
  insensitive to the gap size and is limited by information content (OED_D, injection rank). Joint model: the B0 advantage grows with
  max_gap (+0.52 SD). Interpretation: the learned prior fills large contiguous gaps; it does not recover information that the protocol no longer
  measures. This is a defensible, new mechanistic statement for C2.

## 2. Contact model (Part D): executor reading corrected
- D1: the 1.0 "errors" for electrodes 2 and 10 are by construction (even electrodes never carry current; the predicted term is zero). Their FEM
  change is 8–60× smaller than for electrodes 1 and 9. For injecting electrodes, 99.86–99.997 % of the change lies on on-current channels.
  The uniform-current formula error falls with Δz (0.46 → 0.26 → 0.06): the **support** of the contact signature is confirmed, the **amplitude**
  must come from the FEM, not from the formula. → augmentation uses FEM contact responses.
- D2: even-electrode impedances are not identifiable (expected); misfit 8.2 % → 7.9 %, so the reference mismatch is mostly not contact.
  Fitted σ_bg 0.804 vs sim background 0.745 (ratio 1.079 ≈ ‖Uref_sim‖/‖Uelref‖ 1.075): the reference mismatch is mainly a conductivity scale.
- D3: design rank 16 = the 16 injecting electrodes (expected). **P4 offsets are almost uniform, −0.055 to −0.064 on all 16 injecting
  electrodes, R² 0.97**; P3 uniform −0.015 to −0.035, R² 0.56; P1/P2 small and mixed. This is a common-mode contact drift between reference
  and measurement, largest in P4. The null used (sign flips) is weak; a sim null (objects only, no contact change) is required.

## 3. Decision
Authorized now (CPU, parallel to D2): **M0 — FEM contact-drift library and checks** (`EIT_EAG_M0_PROMPT.md`), no training.
Phase M preregistration (training arms: contact-drift augmentation, mask curriculum) is written after D2 outcome and M0, before any M training.
Open design point for M: a curriculum that trains on dispersed/paired masks removes the "unseen family" property of D/P; to be settled in the M prereg.

# DIRECTOR DECISION — Phase M — 2026-11-04
Verified on disk: report `05_reports/M_COMPONENTS.md` 3e0ef15c…e9eb, provenance fd20f891…8fbc; scripts `15_m_train_arm.py` c4d74aac…50d5de,
`15b_m_evaluate.py` 8a69dbb1…ab8d; best.pt M1 a838649e…5319 (epoch 148, val 0.70262), M2 e7770d4d…03dc, M3 653548a9…98a2fa.

## 1. Results (dev, R1 LOO; sim on the matched 200 test IDs)
| Arm | sim full-data | dev arbitrary masks (4 × 168) | seen C/R | unseen D/P | dev L1 mean | P4 L1 | P1 / P2 / P3 L1 |
|---|---|---|---|---|---|---|---|
| B0 | 0.837 | 0.616 | 0.621 | 0.609 | 0.749 | 0.365 | 0.818 / 0.881 / 0.931 |
| T1 | 0.833 | 0.622 | 0.625 | 0.617 | 0.810 | 0.753 | 0.747 / 0.828 / 0.912 |
| **M1** | 0.830 | **0.660** | **0.672** | **0.643** | **0.851** | 0.751 | 0.835 / 0.883 / 0.934 |
| M2 | 0.830 | 0.620 | 0.623 | 0.616 | 0.750 | 0.362 | 0.819 / 0.890 / 0.928 |
| M3 | 0.828 | 0.638 | 0.645 | 0.629 | 0.770 | 0.453 | 0.821 / 0.871 / 0.934 |
All arms eligible (val ≥ 0.65, G2, G3(a′)). M1 − M3 = 0.0218 > 0.01 → **RECIPE_FIXED: M1** (preregistered rule).

## 2. Reading
- M1 is the information-preserving fix: P4 rises to the T1 level (0.751) while P1–P3 are not lost (all ≥ B0). Sim cost −0.007.
- The arbitrary-mask gain is consistent over k (k = 0…12: +0.03 to +0.10) and holds for unseen families D/P (+0.035).
- Per phantom (arbitrary masks) M1 − B0: P1 +0.023, P2 −0.002, P3 +0.022, P4 +0.133 → most of the gain is P4; without P4 +0.014.
- Curriculum (M2): no arbitrary-mask gain; large gain on KTC levels 2–3 (0.756 / 0.785 vs 0.708 / 0.656), which remove hub electrodes —
  exploratory only, not carried. M3 < M1: no additive benefit (single seed; not interpreted further).
- Limitations to carry into the paper: one seed; dev phantoms used for the M0b amplitude range (with the documented −6.78 % gate exception,
  D-12) and for recipe selection. No amendment is needed: the library is fixed and the sealed test is independent of it.

## 3. Decisions
1. Phase M accepted, **RECIPE_FIXED = M1** (B0 recipe + contact-drift augmentation, p 0.5, ± sign, `library_phys.npz` 7b030819…1f87, RNG 3042).
2. Phase S authorized under `06_prereg/S_PREREG_V1.md`; sealed test protocol fixed now in `06_prereg/G4P_PREREG_V1.md` (not executed).
3. B0, T1–T3, Block C, D2 and Phase M artefacts remain frozen.

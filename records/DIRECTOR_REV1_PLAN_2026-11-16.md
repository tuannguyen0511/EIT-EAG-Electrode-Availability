# DIRECTOR REV1 PLAN (2026-11-16): response to simulated TIM review (Fable 5.2, 2026-11-14)
Decisions by Tuan, 2026-11-16: sealed phantoms may be reused for POST HOC analyses (labelled, never for model selection); E4 = simulation + rename "failure" -> "unavailability"; seed 42 only (Rule 14); ponytail rule (smallest complete change) for all code.
Order: all experiments first, manuscript last (W2).

| Review item | Action | Run |
|---|---|---|
| C1 rho driven by k | E1 within-k rho, partial rho, measured H2 with within-k permutation, mixed model | REV1-A 26 |
| M4 per-seed H2, M6 seed SD, M2 NI lower bound, m1 4 decimals | computed from frozen tables | REV1-A 26 |
| D3 OED sensitivity | E6 prior x{0.5,1,2}, noise x{0.1,1,10}, 5 nonhomogeneous linearisations | REV1-A 27 |
| P1 electrode map | E10 single + adjacent-pair OED map with roles | REV1-A 27 |
| C3 classical on measured masks | E2 classical 168 x 21 + mechanism on measured data | REV1-C 28 |
| P1b hybrid | E11 OED-gated selector, rule fitted on sim only | REV1-C 28 |
| C2 FC U-Net / Denker | E3a level-conditioned FC U-Net (LC); cite Chen 2020 + Denker 15.13 | REV1-B 29, REV1-D 30 |
| E3c imputation | Gaussian conditional imputation + S-CA full-mask | REV1-D 30 |
| Alt. expl. augmentation | E9 physics-agnostic augmentation (PA), same energy | REV1-B 29, REV1-D 30 |
| C4 failure realism | E4 sim: detached electrode (z_e 1e-2, 1), undetected / detected / emulated / false alarm + simple detector | REV1-D 30 |
| P2, P3 TIM metrics | E7 params, MACs, GPU/CPU time vs classical; SNR 60-30 dB on sealed levels | REV1-D 30 |
| M5 no reconstructions | E8 gallery data (no new inference) | REV1-D 30 |
| E3b no-mask ablation | SKIPPED: LC already removes the mask input; answer in response letter | - |
| E5 3 seeds 16-el | SKIPPED (Rule 14): stated as limitation; 16-el section shortened | - |
| E12 OED sampler | SKIPPED: new method, outside revision scope | - |
| E13 symmetry proposition, D4 protocol figure, Fig. 1 overview, references, wording | manuscript stage W2 | - |
Run order: A and C (CPU) in parallel with B (GPU ~7 h); then D.

# DIRECTOR AUDIT — D1 sim-to-real diagnostic (R2) — 2026-10-31
Exploratory, inference-only. Block C results (G3 PASS, G4 FAIL, decision STOP-DEBUG) are unchanged.

## 1. Verification
| Item | Result |
|---|---|
| `03_scripts/11c_d1_sim2real_diagnostic_r2.py` 7894818d…ceee | match |
| `05_reports/D1_SIM2REAL_DIAGNOSTIC_R2.md` b27d4290…075113 | match |
| `04_runs/EAG_D1_diag_R2/provenance.json` dcb71ca9…b2a | match; `model_frozen`, no training, no parameter selection |
| Recovery chain | D1: HARD_STOP (elfaces 0-based) → R1: HARD_STOP (split.csv sample id column is `id`) → R2: COMPLETE. Both fixes are input-parsing only; failed runs retained. **Accepted.** |

## 2. Findings
### 2.1 The decisive evidence is in the input-shift table, not in the probes
`input_shift_groups.csv`, mean |z| of real ΔU_norm against the sim-train distribution, channels measured on a current-carrying electrode
(`meas_on_current`, 284 channels) vs the rest (2072):
| Phantom | on-current mean|z| | other mean|z| | on-current outside [p1, p99] | other outside |
|---|---|---|---|---|
| P1 | 1.50 | 1.40 | 8 % | 17 % |
| P2 | 0.89 | 1.06 | 1 % | 1 % |
| P3 | 0.88 | 0.88 | 0 % | 11 % |
| **P4** | **2.83** | **0.58** | **47 %** | **0 %** |
Only P4 — the failing phantom — shows a strong, selective anomaly, and only on the channels that are most sensitive to electrode contact.
Reference shift (`reference_shift_groups.csv`): on-current channels have Uelref/Uref_sim ≈ 0.91 vs ≈ 1.03 elsewhere for all phantoms
(contact model mismatch, sim z = 1e-6). The extra P4 deviation in ΔU is consistent with a **change of electrode contact between the
reference and the P4 acquisition**. In P4 the false class-2 components lie at r/R ≈ 0.63–0.70 near electrodes 10, 17, 25, 32 (`fp_components.csv`).
Classical reconstruction is less affected because its noise model gives these large-|Uelref| channels very low weight.

### 2.2 Probes
- P-a (reference rescale): +0.004 to +0.027 on 4/4 phantoms; P4 0.192 → 0.196. Consistent but too small to explain G4.
- P-b (mask on-current channels): P4 unchanged, P1–P3 worse. **Not valid evidence against H-z**: B0 was trained only with whole-electrode
  masks; a mask of 284 scattered channels is outside its training distribution.
- P-c (mask 20 % most shifted channels): worse everywhere (same out-of-distribution problem, plus data-chosen).
- P-d (noise σ = 0.2 %): changes ≤ 3e-4. No effect.

### 2.3 Director classification (overrides the script's direction-only rule, which ignored effect size — Director design flaw)
| Hypothesis | Script | Director | Reason |
|---|---|---|---|
| H-z (electrode contact) | inconclusive | **supported (observational)** | selective on-current anomaly in P4 only (2.83 vs 0.58; 47 % vs 0 %); probe P-b invalid for this model |
| H-ref | supported | **weak** | consistent sign, magnitude ≤ 0.027, does not explain P4 |
| H-noise | supported | **not supported** | effects ≤ 3e-4 |
| H-shape | inconclusive | inconclusive | classical also returns a round blob for the thin cross; does not explain the false class-2 blobs |
Limitation: one failing phantom (n = 4 in total). The H-z evidence is observational.

## 3. Decision
**D2 is needed**, targeted at H-z. Not authorized for execution yet; the Director will issue a preregistered D2 plan.
Planned D2 (preliminary, to be preregistered before any training):
- Arm A (cheap, no new simulation): retrain B0 with the 284 on-current channels **always excluded** (train and test). This is standard EIT
  practice for contact-sensitive measurements and is a fixed, physics-based choice, not data-chosen.
- Arm B (if A is insufficient): new simulation with randomized per-electrode contact impedance, different between reference and object
  measurements, so that the network learns the Δz signature.
- Optional: the user's test-time voltage rescale (D1b, inference only) as a third, cheap comparison.
Rules: the 4 KTC training phantoms become the development set; the 21 sealed phantoms stay the only independent test (one-shot);
G2/G3 must be re-checked on sim for any retrained model.
D1b (voltage rescale-to-sim-moments, inference only) remains authorized as already specified.

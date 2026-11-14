# DIRECTOR DECISION — Block C (EIT_EAG pilot) — 2026-10-31
Read-only review of the original files. Nothing was modified or rerun.

## 1. Evidence verification
| Item | Evidence | Status |
|---|---|---|
| Block C report | `05_reports/BLOCK_C_GO_NOGO.md` SHA256 d3b436eb…b451 | PASS (match) |
| Report provenance | `05_reports/BLOCK_C_report_provenance.json` SHA256 241bc363…b4d6 | PASS (match) |
| G3(a′) | `04_runs/EAG_S07_G3/g3a.csv` | PASS (values verified, below) |
| G3(b) | `04_runs/EAG_S07_G3/g3b.csv`, `g3_result.json` | PASS by rule (values verified, below) |
| Exploratory E1–E6 | `04_runs/EAG_S07_G3/exploratory.json` (`used_for_gate_decision: false`) | Verified |
| G4 | `04_runs/EAG_S09_G4_R2/g4_result.json`, `g4_scores.csv`; provenance SHA256 5ac7a208…6ce7 | FAIL (verified) |
| G4 recovery | `EAG_S09_G4/provenance.json` (HARD_STOP, identity Δ 6.48e-5 at sample 742/M121); `EAG_S09_G4_R1/provenance.json` (HARD_STOP, classical-mean check); R2 `09c_g4_finalize_r2.py` | PASS with notes (§2.6) |
| Overall | | **PASS** — evidence complete for a decision |

## 2. Scientific assessment
### 2.1 G3(a′) — location effect at fixed k: supported and robust
Range of family means: k = 6: 0.0275 [0.0239, 0.0310]; k = 8: 0.1267 [0.1224, 0.1312]; k = 10: 0.0980 [0.0908, 0.1055]; all Friedman p_Holm < 1e-80.
3/3 k pass (2/3 required). Without M121 (E1) k = 8 is still 0.0823 → the effect does not depend on the zero-data mask.
Pattern (fig_score_vs_k_by_family.png): the dispersed family D oscillates (worst at k = 4, 8, 12; best at k = 6, 10). This is consistent with
aliasing between the failure pattern and the protocol (injections only from odd electrodes; hubs every 8 electrodes). It is the most
interesting finding of the pilot and is stated here as an interpretation to be tested, not yet a result.

### 2.2 G3(b) — OED beyond k and N_valid: passes the rule, but is NOT robust
- Confirmatory: OED_D ΔR²_m = 0.0812 (pass); log OED_A ΔR²_m = 0.0477 (just below 0.05). G3(b) PASS by the preregistered rule.
- E1 (without M121): OED_D 0.0386, OED_A 0.0138 → both below 0.05. The ΔR² criterion depends on one extreme mask (M121, N_valid = 0,
  OED_D 427.9 vs ≤ 170 for all others). This **materially limits** the claim "OED explains degradation beyond data count".
  Defensible wording: "OED descriptors add explanatory power, mainly by capturing catastrophic configurations".
- **p-values (qualification required):** the models have a random intercept for samples only. OED and N_valid are mask-level variables with
  168 distinct values, so rows are not independent for these terms (no random effect for mask). The reported p-values (0.0, i.e. below
  floating-point range; LR = 26 740 and 14 870) are strongly anti-conservative and must not be read as evidence strength.
  Report LR statistics and ΔR²_m; write p < 1e-300 only with this caveat. A mask-level analysis (168 points, or crossed random effects)
  is required before any paper claim.
- **VIF:** k dummies 24–33 is structural (the reference level k = 0 is a single mask). N_valid 9.7 and OED_D 8.2 are genuinely collinear;
  the N_valid coefficient changes sign between models (+0.051 → −0.046). Interpret only ΔR² and the joint fit, not single coefficients.

### 2.3 G4 — FAIL is established
B0 full-data mean 0.6095 vs classical 0.7465; threshold 0.6965; margin −0.087. Identity 9/9 (≤ 2.2e-16), rescoring 28/28.
Per phantom (L1): P1 0.703 vs 0.697; P2 0.686 vs 0.766; P3 0.857 vs 0.854; **P4 0.192 vs 0.669**.
The fail is driven by P4, with a visible mechanism (fig_g4.png): B0 finds the central resistive object but adds spurious **conductive
blobs near the boundary/electrodes**. P4 has no conductive object, so the conductive half of the KTC score collapses.
The same artefacts appear at L7. Under masks, B0 also degrades faster than classical on P1 (L3: 0.509 vs 0.803).
Without P4, B0 ≈ classical (0.749 vs 0.772). Even so, the rule was fixed in advance and the FAIL stands; the margin (0.087) is far larger
than any numerical uncertainty (≤ 1e-4).
Likely causes (hypotheses, untested): electrode-model mismatch (sim z = 1e-6 vs real contact impedance — artefacts sit at the electrodes),
too little training noise (0.02–0.2 %), shape distribution (no thin non-convex objects in the generator), reference mismatch (‖Uref_sim‖/‖Uelref‖ = 1.075).

### 2.4 G4 recovery integrity
R0 stopped correctly on identity (Δ 6.5e-5 at M121, batch-size-dependent fp16 path). R1 stopped on the classical-mean check because
**the expected value in the Director's coding prompt was wrong** (0.74647508 instead of 0.74649007 — Director arithmetic error; the engineer
was right). R2 restored the frozen inference path (batch-32 emulation), kept the 1e-9 tolerance, passed 9/9 identity and independently
rescored the 28 R1 predictions without rerunning inference. Integrity preserved.
Note (NOT VERIFIED, no impact): R1 real predictions were produced before the batch-32 fix; any numerical effect (~1e-5) is negligible vs the 0.087 margin.

## 3. Preregistration compliance
- G3(a′) per D5, G3(b) per gates + D5 + D9, G4 per gates: **compliant**.
- Decision branch: `PILOT_GATES_V1.md` defines GO (G1, G2, G3 pass and G4 not failed), PIVOT (G3 fails), STOP/DEBUG (G1 or G2 fails).
  **The case "G3 pass, G4 fail" is not covered** by the original rules. The STOP-DEBUG branch used in C3 comes from the Director GO document
  (2026-10-30, written before results). → **Clarification required and given here (D-10):** "G3 pass + G4 fail" = STOP-DEBUG of the
  sim-to-real path only; the H2 analysis is not reopened.

## 4. Director decision
C3 suggested: STOP-DEBUG. **Director decision: STOP-DEBUG (time-boxed), not GO, not PIVOT.**
- Not GO: G4 failed under a pre-fixed rule.
- Not PIVOT: G3 passed; the location effect is strong and robust in simulation, which is the scientific core.
- STOP-DEBUG means: phase 2 (100k training, 21-phantom one-shot test, paper) is **not authorized** until the sim-to-real failure mode is
  understood. The pilot's sim result (H2) is retained as is.

## 5. Next authorized action — D1 diagnostic only (no training, no new simulation)
Scope: explain the G4 failure mode with existing artefacts. Time box: 1 working day.
Permitted inputs: the 4 KTC training phantoms (data1–4, ref, true1–4); R2 predictions (`04_runs/EAG_S09_G4_R2/predictions.npz`);
S01 classical outputs; SIM_KTC32_V1 train/val/test files (read-only); B0 checkpoint (inference only, frozen path).
Tasks:
1. Artefact map: for each phantom × level, area and location (distance to boundary, angle to nearest electrode) of false-positive class-2 and class-1 pixels.
2. Input shift: per channel, compare real ΔU_norm (4 phantoms) with the distribution over the 4800 sim training samples (z-score per channel,
   fraction of real channels outside the sim 1st–99th percentile; group channels by whether they touch an injecting electrode or a hub).
3. Reference shift: per-channel ratio Uelref / Uref_sim; correlation with the channels that drive the artefacts.
4. Sensitivity probe (inference only, frozen model): repeat P4 L1 with (a) ΔU scaled by Uref_sim/Uelref per channel, (b) the 20 % most
   OOD channels masked. Report score changes. These probes are diagnostic and must not be used to select anything.
Prohibited: training, fine-tuning, any change to B0, new simulation, EvaluationData*, SIM_KTC32_V2, changing any gate.
Acceptance: a report `05_reports/D1_SIM2REAL_DIAGNOSTIC.md` that names the dominant cause with quantitative evidence, or states that none
of the four hypotheses is supported.
Amendment required: **D-10** (this file) — record in RUN_REGISTRY before D1 starts. After D1 the Director decides on D2 (a pre-specified,
physics-motivated domain-randomisation retrain; the 4 training phantoms then become a development set and the 21 sealed phantoms remain
the only independent test).

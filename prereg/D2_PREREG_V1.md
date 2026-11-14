# D2 PREREGISTRATION V1 — sim-to-real repair (EIT_EAG) — 2026-11-01
Author: Director. Written after D1/D1b, before any D2 code or training. Changes after the D2 run starts require a new written amendment.
Scope: new candidate models only. B0, Block C results (G3 PASS, G4 FAIL) and the S05 checkpoint selection are frozen and are not re-evaluated.
The 4 KTC training phantoms are the **development set** (already seen in D1/D1b: dev results are not confirmatory).
The 21 sealed `EvaluationData*` phantoms are not opened in D2; the one-shot sealed test needs a separate Director authorization.

## 1. Hypotheses
- **H-amp:** real ΔU_norm is broader than sim-train (D1b: global b = 1.20–1.44). Prediction: training with random global gain (T2), or the
  fixed test-time rescale R1, raises dev scores without breaking sim G2/G3.
- **H-z:** contact-sensitive channels (`meas_on_current`, 284 channels) carry a session-specific shift (P4). Prediction: a model that never uses
  these channels (T1) is robust on P4 with little loss on sim.
- **H-amp descriptive check (D2a, no model):** real ‖x‖₂ (full data) lies in the upper tail of the sim-train ‖x‖₂ distribution.

## 2. Arms (fixed; no other arm, hyperparameter or range may be added after results)
All arms: B0 recipe exactly (`05_train_b0_seed42.py`: SIM_KTC32_V1, 4800 train / val split of split.csv, FC-UNet, AdamW lr 1e-3, wd 1e-4,
cosine, 150 epochs, batch 32, same training mask and noise sampling, same class weights, best epoch by val mean KTC on the 13 fixed val masks), seed 42.
| Arm | Change vs B0 |
|---|---|
| B0 | none (existing checkpoint, frozen) |
| T1 | `meas_on_current` channels always removed: m_c ← m_c·(1 − oncur_c) in training, validation and every evaluation |
| T2 | training only: signal ← g·signal per sample, ln g ~ U(ln 0.67, ln 1.5), drawn from a separate RNG stream (seed 1042) after noise, before masking. Range chosen to cover the D1b b values (disclosed, dev-informed) |
| T3 | T1 + T2 |
Test-time variants, applied to every arm: **R0** none; **R1** global affine in z-space (z = (x − μ_sim)/σ_sim, z′ = clip((z − a)/b, ±8),
x′ = μ_sim + σ_sim z′; μ_sim, σ_sim = per-channel sim-train moments, ddof 0; a, b = mean and std of z pooled over used channels).
For dev, a, b are leave-one-phantom-out. For a future sealed test, a, b are estimated from all 4 dev phantoms and frozen now (stored).
→ 8 configurations: {B0, T1, T2, T3} × {R0, R1}.

## 3. Fixed analysis
- **Sim checks per arm** (R0 only; R1 is defined for real data): the S06 battery (same 200 test IDs, same 196 masks, scores per unique mask),
  G2 rule (full-data mean ≥ 0.70 and Spearman ρ(score, k) < 0) and G3(a′) rule (D5: Friedman across families at k = 6, 8, 10, Holm m = 3,
  range ≥ 0.02, pass at ≥ 2/3). G3(b) reported descriptively only. B0 values are taken from Block C, not recomputed.
- **Dev:** 4 phantoms × 7 levels, official KTC score. Primary dev metric = L1 mean over 4 phantoms (same as G4). Secondary = 28-image mean;
  P4 L1; FP class-2 area. Classical reference from `04_runs/EAG_S09_G4_R2/g4_scores.csv` (L1 mean 0.7464901).
- **Eligibility:** arm val best ≥ 0.65, sim G2 pass, sim G3(a′) pass.
- **Dev criterion (G4 form):** primary dev ≥ classical L1 mean − 0.05 = 0.6964901.
- **Candidate for the sealed test:** among eligible configurations meeting the dev criterion, the highest 28-image mean; if two are within
  0.01, the simpler one (order B0 < T1 < T2 < T3; R0 < R1).
- No statistical claim is made from dev (n = 4). All dev numbers are reported as development results.

## 4. Stopping conditions
- HARD_STOP: any input SHA mismatch; B0 identity failure (B0 R0 dev predictions must equal `predictions.npz`; B0 R1 must equal D1b R1
  predictions in score to 1e-9); non-finite loss; any path containing `EvaluationData`; any use of SIM_KTC32_V2.
- Arm failure (val best < 0.65 or crash after one documented resume): arm not eligible; no re-tuning.
- Outcome A — a candidate exists: STOP; Director decides on the sealed one-shot test (separate amendment, G4′).
- Outcome B — no candidate: STOP-DEBUG continues; next step D3 (new simulation with per-electrode contact-impedance randomisation and wider
  contrast), which needs its own preregistration. The sim H2 results are unaffected.
- Time box: 4 days of compute.

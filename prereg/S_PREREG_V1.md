# PHASE S PREREGISTRATION V1 — scale-up, seeds, H2 confirmation (EIT_EAG) — 2026-11-04
Author: Director. Written after Phase M, before any Phase S code. This is also the written amendment that authorises SIM_KTC32_V2.

## 1. Data
- Training: SIM_KTC32_V2, all 100 000 samples (`02_data_sim/SIM_KTC32_V2/sample_{id:06d}.mat`, ids 1–100000; manifest SHA256
  5844570285c7ecd8a0cea7a1d5ca0270a58dda55396912688aa07c40d853f6d0; same generator as V1; Uref identical to V1; no duplicate U with V1).
- Validation (checkpoint selection): V1 `val` split (600) with the 13 fixed val masks — unchanged.
- Test: V1 `test` split (600 ids) with the 196-mask battery (168 unique) — unchanged. V1 train is not used.
- Real: KTC training phantoms 1–4 = dev (developmental). Sealed set only under `G4P_PREREG_V1.md`.

## 2. Arms × seeds (9 runs)
| Arm | Recipe |
|---|---|
| S-B | B0 recipe (reference) |
| S-T | T1 recipe (284 on-current channels always removed) |
| S-CA | M1 recipe (contact-drift augmentation, fixed in Phase M) — **the candidate for G4′** |
Seeds 42, 43, 44 (model init, data order, mask/noise RNG = seed; augmentation RNG = 3000 + seed).
Training changes forced by scale (identical for all arms): 40 epochs, cosine T_max = 40, batch 32, AdamW lr 1e-3, wd 1e-4, fp16;
best epoch by val mean KTC (13 val masks). Class weights: the V1 file `class_weights_v1.json` unchanged (V2 class fractions within 0.08 pp of V1, A-2 report). Sim moments μ_sim, σ_sim for R1: V2 train, ddof 0.

## 3. Fixed analyses
3.1 Sim, per run: G2 (full-data mean ≥ 0.70, Spearman ρ(score, k) < 0) and G3(a′) (D5 rule) on the 600 test ids. Report arm mean ± sd over seeds.
3.2 **H2 confirmatory (S-CA, 3 seeds; S-B, S-T reported alongside):**
  - H2a: G3(a′) passes for each seed (≥ 2 of k ∈ {6, 8, 10}).
  - H2b: mask-level analysis (168 unique masks; mask score = mean over the 600 test samples and the 3 seeds; M121 excluded in the primary,
    included as sensitivity): OLS score ~ C(k) + N_valid; adding OED_D gives ΔR² ≥ 0.05 and permutation p < 0.05 (10 000 permutations of
    OED_D within k strata, seed 0). Same for log OED_A and inj_rank as secondary (Holm, m = 3). Leave-one-family-out CV gain reported.
  - H2c (mechanism, descriptive): same analysis for the classical scores (S08) and for S-CA − classical on the 200 shared ids, descriptors as A1.
3.3 Dev (R1 LOO with V2 moments): KTC levels (4 × 7) and arbitrary masks (4 × 168), per seed and seed mean, all 3 arms.
3.4 R1 freeze for G4′: a, b from all 4 dev phantoms per arm with V2 moments → `r1_frozen_params_S.json` (hashed before any sealed access).

## 4. Stopping / integrity
HARD_STOP on V2 manifest mismatch, input SHA mismatch, non-finite loss, `EvaluationData` access. A crashed run may resume once from its own
`last.pt`. A run with val < 0.65 is reported as failed (no re-tuning, no replacement seed). No arm, seed or epoch count may change after results.
After Phase S: Director review, then the sealed test under G4′ exactly as preregistered.

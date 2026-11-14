# PHASE M PREREGISTRATION V1 — method components (EIT_EAG) — 2026-11-03
Author: Director. Written after D2, before any Phase M code. Changes after the M run starts need a written amendment.
Frozen and not re-evaluated: B0, T1–T3 checkpoints, Block C and D2 results. Dev = KTC training phantoms 1–4 (developmental, not confirmatory).
Not used: `EvaluationData*` (sealed), `SIM_KTC32_V2`. R1 (LOO for dev) is the standard real-data pre-processing for every arm.

## 1. Questions
- Q-CA: does physics-based contact-drift augmentation (M0b library) give the P4 robustness of T1 without losing information on P1–P3 and under masks?
- Q-CU: does an injection-loss-weighted mask curriculum improve arbitrary-mask performance (sim and real dev) without breaking G2/G3(a′)?

## 2. Arms (fixed; B0 recipe exactly, SIM_KTC32_V1, seed 42, same mask/noise RNG stream as B0)
| Arm | Change vs B0 |
|---|---|
| M1 (CA) | contact-drift augmentation: per training sample, with probability 0.5 (RNG seed 3042): U ← U + s·D′_n, n ~ U{0…3999}, s ~ ±1, D′ from `04_runs/EAG_M0b_contact_phys/library_phys.npz` (key `D`, 7b030819…1f87); applied to raw U before noise and normalisation; Uref unchanged |
| M2 (CU) | curriculum: in the random-set branch of the B0 mask sampler, draw 4 candidate sets of the same k from a separate RNG (seed 2042); with probability 0.5 use the candidate with the fewest retained injections (ties: first), otherwise the B0 draw. Contiguous branch and full-mask branch unchanged. Families stay C and R only (D, P remain unseen) |
| M3 (CA+CU) | M1 + M2 |
Existing comparators: B0, T1 (frozen checkpoints).

## 3. Fixed analysis
- Sim: val best; S06 battery on the frozen S08 first-200 test IDs; G2 and G3(a′) rules as in D2; B0/T1 sim values from frozen files (B0 on the same 200 IDs).
- Dev levels: 4 phantoms × 7 KTC levels, R1 LOO; L1 mean (criterion ≥ 0.6964901), 28-image mean, P4 L1, FP class-2 area.
- **Dev arbitrary masks (new, H1-aligned):** 4 phantoms × 168 unique battery masks, subsampled from the complete real acquisitions with the
  physical mask rule, R1 LOO, official score. Report mean overall and by family (seen C/R vs unseen D/P) and by k.
- Arms evaluated: B0, T1, M1, M2, M3, all with R1.

## 4. Selection of the Phase S recipe
eligible = val best ≥ 0.65, G2 pass, G3(a′) pass, dev L1 mean ≥ 0.6964901.
Recipe = eligible arm with the highest dev arbitrary-mask mean; if the top two differ by ≤ 0.01, the simpler one
(order B0 < T1 < M2 < M1 < M3). No inferential claim from dev (n = 4 phantoms).

## 5. Stopping
HARD_STOP on input SHA mismatch, non-finite loss, `EvaluationData` or `SIM_KTC32_V2` access, B0 R1 dev L1 scores ≠ D2 values (1e-9).
Arm crash after one documented resume or val < 0.65 → not eligible, no re-tuning. No arm, range or probability may be added after results.
Outcome: recipe fixed → Director writes the Phase S amendment (V2 100k, 3 seeds) and the G4′ sealed-test prereg before Phase S training.

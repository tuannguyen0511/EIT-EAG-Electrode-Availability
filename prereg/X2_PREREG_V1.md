# PHASE X2 PREREGISTRATION V1 — 16-electrode generality (EIT_EAG) — 2026-11-12
Author: Director. Written after X1 review, before any 16-electrode training. Builds on `06_prereg/X_PLAN_16EL_V1.md` (predictions P-X1…P-X3).
X1 artefacts (`04_runs/EAG_X1/`, `02_data_sim/SIM_16EL_V1/`) are frozen and not regenerated.

## 1. Decisions on X1 issues
- **D1 seen/unseen.** Unit = canonical 208-channel mask (203). A mask is *seen-family* if any alias is in C or R, else *unseen-family* (D/P only).
  The 19 masks with aliases in both are counted as seen. Because the training sampler draws arbitrary random sets, "unseen" means
  "pattern family not targeted by the sampler", not "never possible in training"; reported with that wording. Orbit-level summaries
  (rotation/reflection orbits from `symmetry16.json`) are reported alongside.
- **D2 registration.** Accepted as a fixed calibration: the selected transform is the identity (T = 1) for both datasets, which is the a-priori
  expectation (simulation and real reconstructions share the EIDORS `calc_slices` frame), with margins 0.49 and 0.37 over the next option.
  A choice among 8 discrete options with this margin cannot tune results; disclosed as "label-assisted orientation check".
- **D3 normalisation.** Both datasets use their own measured reference: REAL02 `vh_clean`; REAL01 the per-case `vh` field (present in all
  22 files). The X1 QA with a simulated Uref proxy for REAL01 is descriptive only. HARD_STOP if REAL01 `v_diff_clean` differs from
  `V_diff_Practical_208(:, case)` by more than 1e-6 relative, or if `vh` is missing/non-finite.

## 2. Arms and training (6 runs)
B16 = B0 recipe; CA16 = B0 recipe + contact-drift augmentation (`04_runs/EAG_X1/contact_library_16.mat`, probability 0.5, ± sign, added to raw U
before noise and normalisation). Seeds 42, 43, 44. Data: SIM_16EL_V1 train 50 000; validation = first 600 val ids × 8 fixed val masks
(full; contiguous k = 1…6 starting at electrode 1; one random k = 4 set drawn with seed 7); test = first 600 test ids.
Recipe: FC-UNet as B0 with input 416 (= 2 × 208), output 256 × 256 trained on `gt256`; AdamW 1e-3, wd 1e-4, cosine, 60 epochs, batch 32, fp16,
class weights `class_weights_v1.json` (16-el class fractions within 0.1 pp of KTC V1), noise as B0, mask sampler as B0 with k ∈ {1,…,6}
(20 % full, else 50 % contiguous / 50 % random set), physical channel rule of X1. Best epoch by val mean 3-class KTC score.

## 3. Evaluation (fixed)
- **Sim (600 test × 203 masks):** 3-class KTC score at 256 × 256; G2 (full-data mean ≥ 0.70, Spearman ρ(score, k) < 0).
- **P-X1 (confirmatory):** for every orbit with ≥ 2 members (mask score = mean over 600 samples and 3 seeds, B16), within-orbit range.
  Supported if the median within-orbit range ≤ 0.01 **and** ≤ 0.2 × the median between-orbit range of mask means at the same k.
- **P-X3 (confirmatory):** mask level (203 masks; masks with N_valid = 0 excluded), OLS score ~ C(k) + N_valid, add OED_D: ΔR² ≥ 0.05 and
  permutation p < 0.05 (10 000 within-k permutations, seed 0; Holm m = 3 with log OED_A and inj_rank), B16 3-seed mean.
- **Real (REAL01 cases 01–22; REAL02 79 cases):** P1 normalisation with the measured reference; R1 in z-space with sim-train moments
  (ddof 0), a, b leave-one-case-out within each dataset; prediction 256 → 64 × 64 by 4 × 4 average of logits then argmax; object = class 1 ∪ 2;
  identity transform. Primary real metric: binary object Dice (inside the disk); secondary IoU; REAL02 single-material cases: class-correct Dice.
  Conditions: full data and 203 masks. Classical: EIDORS one-step GN as `datathuctien.m` (j2c2, fixed hyperparameter) restricted to the valid
  channels, binarised by Otsu on |x| inside the disk (no GT use).
- **P-X2 (confirmatory, "no benefit" prediction):** paired over the 101 real cases (3-seed means, mean over 203 masks), Δ = Dice(CA16) − Dice(B16).
  Prediction supported if the 95 % bootstrap CI (10 000, seed 0) includes 0 **or** the mean Δ < 0.01.
- Descriptive: real mask-level P-X3 analysis; seen vs unseen; per k; B16/CA16 vs classical paired CIs.

## 4. Stopping
HARD_STOP on input SHA mismatch (X1 provenance), non-finite loss, REAL01 cases 23–35 access, `EvaluationData` access. One documented resume per run.
Val < 0.65 → run reported failed, no replacement. No arm, seed, metric or threshold changes after results.

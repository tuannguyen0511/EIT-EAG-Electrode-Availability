P1. Voltage normalisation (sim and real identical):
    ΔU_norm = (U − U_ref) / s,  s_i = max(|U_ref,i|, 0.05 · max_j |U_ref,j|)  (elementwise floor avoids division by near-zero channels). Real: U_ref = Uelref. Sim: U_ref = homogeneous 0.745 S/m solution.
P2. Network input: x = [ΔU_norm ⊙ m, m], m ∈ {0,1}^2356 from `mask_physical`. Masked entries are exactly 0.
P3. Training noise (online, sim only): ΔU_noisy = ΔU + ε, ε_i ~ N(0, (a·|U_ref,i| + b·max|U_ref|)²), a ~ U(0.0002, 0.002) per sample (0.02–0.2 %), b = 0.0001 (0.01 % of max). Applied before normalisation. [ADAPT] Rationale (director, after S01): `KTCFwd.SetInvGamma` takes PERCENT arguments, so the official KTC noise model (0.05, 0.01) means 0.05 % relative + 0.01 % of max; the range brackets it.
P4. Training masks (online): with p = 0.2 full data; else family C or R with equal probability, k ~ U{2,4,…,12}, C rotation uniform over all 32 start electrodes, R uniform random subset. D and P never used in training.
P5. Model B0 (FC-UNet): Linear(2·2356 → 64·64) → reshape 1×64×64 → U-Net, 4 levels, channels 32/64/128/256, BatchNorm, ReLU → bilinear upsample to 256×256 → 3-class logits.
P6. Loss: cross-entropy with class weights = inverse class frequency on the sim train split (computed once, recorded). Optimiser AdamW, lr 1e-3, weight decay 1e-4, cosine schedule, 150 epochs, batch 32, AMP allowed.
P7. Model selection: checkpoint with best mean KTC score on a FIXED validation set = 600 val samples × 13 masks (full + C and R at k = 4, 8, 12, two masks each, drawn once with seed 7 and saved). No other selection.
P8. Seeds: 42, 43, 44. Identical everything else.
P9. Evaluation: sim test (600 samples) × all masks of `mask_battery_v1.json`, all 3 seeds. Metric = `KTCScoring.scoringFunction` on argmax segmentation. Also per-class Dice (secondary).
P10. Classical baseline: official KTC linear reconstruction (Tikhonov + smoothness prior + Otsu, as `main.py`, σ0 = 1, z = 1e-6, Mesh_sparse, noise model `SetInvGamma(0.05, 0.01, Uelref)` = 0.05 % + 0.01 % of max) restricted to valid measurements of each mask. Run on the FIRST 200 sim-test samples in `split.csv` order × all battery masks (fixed now to bound compute).
P11. OED (per mask, on Mesh_sparse, σ0 = 1, z = 1e-6, prior SMPrior(0.115, 0.05²), noise model as P10):
     Γ_post(M) = (J_Mᵀ Γ_n,M⁻¹ J_M + LᵀL)⁻¹;  OED_A(M) = tr Γ_post(M) / tr Γ_post(full);  OED_D(M) = logdet Γ_post(M) − logdet Γ_post(full). Use Cholesky.
P12. Real sanity (G4): B0 (all 3 seeds) and P10 baseline on the 4 KTC training phantoms, full data and official levels 2–7. Report only; never used for any choice.


# DIRECTOR REVIEW REV1-A (2026-11-16): ACCEPTED
Runs: 04_runs/EAG_REV_A_stats, 04_runs/EAG_REV_A_oed. Self-checks passed (0.0487 ~ paper 0.049; seed-mean 0.1468; S04 OED reproduced < 1e-8).

Decisions for W2 manuscript:
1. Sim-to-real claim: keep rho = 0.92 (167 masks) but state that k alone gives 0.89; within-k pooled rho = 0.37 (phantom-cluster bootstrap 95% CI 0.20 to 0.47); partial rho given k and N_valid = 0.47 (0.14 to 0.54). Percentile CIs from phantom resampling are conservative (resampled means are noisier, so rho is biased low); lower bounds > 0 carry the claim. Wording: "associated, more weakly than in simulation", never "transferred".
2. Measured H2 (exploratory, post hoc): OED_D dR2 = 0.049, OED_A dR2 = 0.083 (both within-k permutation p = 1e-4, Holm 2e-4); LOFO gains 0.021 and 0.086. Report both; preregistered descriptor remains OED_D (confirmatory only in sim). Note: on measured data the trace-type descriptor was the stronger predictor.
3. Mixed model (crossed phantom and mask effects, 3507 obs): OED_D_z coefficient -0.064 (95% CI -0.084 to -0.044). Boundary warning = a variance component at ~0; fixed effect unaffected. Use as supporting sentence only.
4. Sealed: S-CA 0.5572 (seed SD 0.0017), S-B 0.4910 (0.0130), S-T 0.5197 (0.0118), classical 0.4910 (10.3114 vs 10.3117 sums -> print 4 dp). Hierarchical bootstrap S-CA - classical 0.066 [-0.043, 0.166]; S-CA - S-B 0.066 [0.019, 0.132]. NI by interval criterion holds (lower bound -0.043 > -0.05).
5. M4: sim dR2 per seed 0.145 / 0.143 / 0.152 -> add to Table II.
6. CORRECTION FOUND: frozen OED (S04) was linearised at homogeneous 1 S/m (sigma0 = ones in 04_oed_descriptors.py), not 0.745 S/m. Methods must state 1 S/m. Sensitivity: 0.745 S/m gives tau = 0.993, sim dR2 0.145, measured 0.048 -> immaterial.
7. E6: tau 0.948-0.993 over all 10 perturbations; sim dR2 0.101-0.157 (all p = 5e-4 at 2000 perms); measured 0.014-0.064. Shorter prior correlation (x0.5) weakens both (sim 0.101, measured 0.014, p = 0.014): a short prior length rewards fine-scale information that the measured data, with model error, cannot use. Goes into an appendix table + one sentence in Results.
8. E10: sinks (E1, E9, E17, E25) have OED_D 34.6-37.5 vs 4.5-7.0 for measuring-only electrodes. Main text: merge into the new protocol-role figure (review D4 + P1). Pair map -> same figure, second ring.
Next: REV1-B (GPU) and REV1-C (CPU) can run now; REV1-D after B.

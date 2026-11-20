# DIRECTOR REVIEW REV2-B (2026-11-19): ACCEPTED (post hoc)
Read directly: model_variant_means.csv, DONE.json, execution.log (CIs), audit_hf1.json, gain_estimators_by_phantom.csv, n1_dev_only_params.json, per_phantom_3seed_means.csv.
Integrity: 276/276 units, 85,272 score rows, provenance COMPLETE. EXIT_CODE=120 = stdout flush after outputs; HF1 audit VERIFIED_COMPLETE -> accepted, no rerun.

Results (21 measured phantoms, mean KTC; 95% bootstrap CI):
- S-B : N0-REF level +0.054 [-0.013, 0.129]; mask +0.073 [0.018, 0.144]. N1 +0.044 / +0.054. N2 -0.030 / -0.022.
- S-CA: N0-REF level -0.012 [-0.082, 0.055]; mask +0.041 [0.002, 0.095]. N2 -0.098 [-0.164,-0.042] / -0.060.
- S-CA - S-B: REF level +0.066 [0.021, 0.128], mask +0.037 [0.017, 0.063]; N0 level +0.000 [-0.008, 0.008], mask +0.005 [-0.000, 0.011].
- Per phantom (level): differences concentrated in L1P3, L2P2, L4P2, L5P3, L6P1, L7P1 (|delta| up to 0.5; segmentation flips). Spearman |g-1| vs (S-CA - S-B, REF) = 0.66 (p = 0.001); vs (S-B N0 - REF) = 0.53 (p = 0.014).

Interpretation:
1. The S-CA advantage over S-B disappears after a one-parameter inference-time gain normalisation (N0). The measured benefit of contact augmentation is therefore explained by robustness to a global gain offset, consistent with REV2-A (offset = global gain, R2 0.91-0.96).
2. Gain normalisation helps S-B on both scopes; for S-CA it helps on masks but is neutral on levels (S-CA already absorbs the gain). N0 is not superior everywhere: L5P3 (-0.41 for S-CA) and L6P1 (-0.36/-0.37) get worse -> report per-phantom spread, no claim of uniform improvement.
3. R1 is required (N2 worst for both arms). Frozen R1 (N0) >= dev-refitted R1 (N1) -> R1 choice is not tuned to the evaluation set.
4. Note: REV2-A dose-response used the residual-fit g (Spearman -0.12); REV2-B uses median ratio over on-current + neighbour-1 channels (0.66). The two estimators must be reconciled in the paper: report the REV2-B estimator (simple, inference-time), mention REV2-A fit as decomposition only. Executor not required; Director handles in W3.

Paper scope (W3): post hoc analysis; preregistered results unchanged. Augmentation renamed and framed as "contact/gain perturbation"; Discussion states that equal benefit is obtained by inference-time gain normalisation without retraining; limitation: 21 phantoms, effect driven by ~6 phantoms.
Open question for REV2-C: does training-time gain augmentation (GA) reproduce S-CA, and does GACA add anything beyond GA?
Next: REV2-C (seed 42), then W3.

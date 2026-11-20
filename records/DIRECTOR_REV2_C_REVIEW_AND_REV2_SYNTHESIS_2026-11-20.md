# DIRECTOR REVIEW REV2-C + REV2 SYNTHESIS (2026-11-20): ACCEPTED (post hoc). REV2 CLOSED.
Read directly: EAG_REV2_C_eval/{model_summary, paired_bootstrap_95, training_summary, scores_all}.csv, EAG_REV2_C_operator/execution_hf2.log, GA_s42/GACA_s42 folders.
Integrity: TASK_PASS EXIT 0; 840/840 checkpoints; 424,494 rows; official scorer + 196/168 mask identity + sealed-input SHA PASS; N1 dev-only.
All comparisons are seed 42 vs seed 42 (S-B level 0.482, S-CA 0.555 here; 3-seed means 0.491/0.557 elsewhere - do not mix in one table).

## REV2-C results (n = 21 measured phantoms; 10k paired bootstrap)
Sim (100,800 samples): S-B 0.756, S-CA 0.751, GA 0.751, GACA 0.747 -> perturbation training costs <= 0.009 on simulation; seen/unseen pattern unchanged.
Measured, mean KTC (REF):        level   mask
  S-B                            0.482   0.501
  S-CA                           0.555   0.552
  GA                             0.564   0.613
  GACA                           0.595   0.610
Contrasts (level | mask):
  GA - S-B     +0.081 [0.027, 0.151] | +0.112 [0.045, 0.194]
  GA - S-CA    +0.008 [-0.052, 0.072]| +0.061 [0.016, 0.118]
  GACA - GA    +0.032 [0.001, 0.084] | -0.003 [-0.012, 0.004]   (Director check; level gain driven by L3P1 +0.50)
  GACA - S-CA  +0.040 [-0.027, 0.115]| +0.058 [0.013, 0.117]
Gain normalisation (N1) on GA/GACA: -0.008/-0.035 level, -0.020/-0.019 mask -> redundant once gain variation is trained in.

## Level vs mask consistency
Direction consistent for GA - S-B (both > 0). GA vs S-CA: equal on levels, GA better on masks. Contact library beyond gain: no mask effect, borderline level effect from one phantom -> not supported.

## Synthesis A-D
A: measured offset = global multiplicative gain (R2 0.91-0.96; contact term ~0.0002).
B: one-parameter inference-time gain normalisation removes the S-CA vs S-B gap.
C: training-time gain perturbation alone matches S-CA on levels and exceeds it on masks; contact perturbation adds no reliable benefit.
D: non-inferiority vs classical borderline (BCa low -0.051; v2 GT +0.045); H2 increment of OED_D largely shared with retained-injection count/rank; G3 robust; augmentation benefit needs the large training set; L1P3 false conductive pixels.
=> The "contact-aware" mechanism is not supported. The measured benefit of the augmentation is robustness to a global gain mismatch between simulation and the KTC hardware.

## Manuscript permissions (W3)
Allowed / required:
1. Pre-registered results (S-B, S-CA, H1-H3, G-gates) stay as primary, numbers unchanged; S-CA keeps its name in tables but text describes it as "contact/gain perturbation", mechanism attributed to gain.
2. REV2 analyses in one post hoc subsection + table with an analysis-type column: gain decomposition (A), inference-time normalisation (B), GA/GACA (C), sensitivity analyses (D). Label all as post hoc, single seed, 21 phantoms.
3. GA/GACA must NOT replace S-CA as the headline model, and GACA's 12.50 level sum must not be compared with leaderboard entries.
4. Abstract: one sentence on the gain finding; non-inferiority wording per REV2-D decision; OED claim reframed (protocol-derived descriptors).
5. Practical recommendation allowed: "simulate a global gain spread in training or normalise gain at inference".
Not allowed: claims of contact-impedance compensation; "robust" without test; multi-seed statements for GA/GACA.
Next: Director writes W3 (no further runs).

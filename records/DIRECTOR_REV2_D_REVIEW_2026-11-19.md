# DIRECTOR REVIEW REV2-D (2026-11-19): ACCEPTED with declared limitation
Read directly: gt_provenance, gt_version_means/paired, all_background_levels, noninferiority_margins, bca_intervals, pilot_2x2, h2_sensitivity, h2_matched_pairs, g3_sensitivity, classwise_levels_v3, classwise_gallery_L1_P3, classical_timing, conclusion_change_flags.
Limitation accepted: LC/PA/IMP (post hoc, seed 42) have no stored predictions -> no v2 rescoring; they are reported on v3 only. No rerun ordered (not decision-relevant).

Findings and decisions:
1. GT provenance: all 25 GT files (4 training + 21 evaluation) match KTC v3 (Zenodo 10986692). Cite v3; state corrected GT.
2. v2 GT sensitivity: all scores fall (networks -0.044 to -0.053, classical -0.028). S-CA - classical: +0.066 (v3) vs +0.045 (v2). Same direction, smaller gap. S-CA sum 11.70 (v3) / 10.68 (v2). Leaderboard ranking statement REMOVED (not comparable; classical 9.74 on v2 still far from the 6.50 in the challenge paper - unexplained, state as such).
3. Trivial reference: all-background 0.319 (sum 6.70). Gains over trivial: classical +0.172, S-CA +0.238. Margin 0.05 = 29 % of the classical gain over trivial. Add row to Table III.
4. Non-inferiority: met under the pre-specified mean criterion; percentile interval lower bound -0.042 (> -0.05); BCa lower bound -0.051 (borderline, misses by 0.001); fails at margin 0.03, holds at 0.08. Report all honestly; abstract wording "met the pre-specified non-inferiority criterion; the interval-based check is borderline (BCa lower bound -0.051)".
5. BCa for other contrasts: augmentation gain 0.066 [0.027, 0.154]; within-k rho 0.37 [0.25, 0.50]; partial rho 0.47 [0.34, 0.61] -> use BCa in the paper.
6. Pilot 2x2 (levels): pilot no-aug 0.539, pilot aug 0.512, final no-aug 0.491, final aug 0.557; interaction +0.093 [0.019, 0.196]. Augmentation helps only with the 100k set; vs best no-aug model the gain is +0.019. Report table; Discussion rewritten accordingly.
7. H2 sensitivity (key): pre-registered linear base -> dR2 0.147 (sim). Spline N_valid base -> 0.084 (sim, LOFO +0.10, still > 0.05) and 0.079 (measured, LOFO +0.12). Extended base (spline + log N_valid + number and rank of retained injections) -> 0.013 (sim, LOFO negative), 0.004 (measured, n.s.). Matched pairs (same k, |dN_valid| <= 5 %, 375 pairs): Spearman -0.14 (p = 0.008).
   -> The location effect is real and protocol-predictable, but OED_D carries largely the same information as the retained-injection count/rank. Reframe contribution: "protocol-derived descriptors (information loss and retained injections) predict the location effect"; OED_D is not uniquely superior. Pre-registered H2 still reported as met.
8. G3: k=8 family range without M121 0.051-0.055 (> 0.02) -> G3 conclusion unchanged; report both.
9. Class-wise SSIM (levels): S-CA class1 0.64 / class2 0.47; S-B 0.58 / 0.41; classical 0.50 / 0.48; trivial 0.30 / 0.34. L1 P3: networks class1 0.53-0.54 vs classical 0.51; class2 0.12-0.31 vs 1.00 (false conductive pixels) -> rewrite L1 P3 sentence.
10. Classical timing: precomputed matrix 1.72 s vs solve 1.82 s -> time dominated by interpolation and segmentation; keep comparison with that statement.
Next: REV2-B, then REV2-C.

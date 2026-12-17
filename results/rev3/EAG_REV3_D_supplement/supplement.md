# REV3-D supplement

Post hoc, CPU-only CSV extraction. Frozen HF2 results and manuscript/Table V are unchanged.

D = mean KTC(S-CA) - mean KTC(classical). All numeric values use full-precision CSV inputs; display rounding does not enter comparisons.

## 1. uncorrected target-frame gain offset stress test (frozen N0 calibration)

This is not gain-estimator uncertainty. Counts use strict inequalities; 21 existing stress scenarios.

| Metric | Value | n |
| --- | --- | --- |
| mean_D | -0.0596136500893 | 21 |
| min_D | -0.0918857993264 | 21 |
| max_D | -0.0188190297251 | 21 |
| count_D_lt_0 | 21 | 21 |
| count_D_lt_0p05 | 21 | 21 |

## 2. Point estimates relative to +0.05

GT extrema use 17 perturbations excluding baseline_v3. A3 GT sensitivity uses the earlier G4P prediction path; D N0/N1 use the C evaluation path. The two baseline estimates are reported separately and are not forced equal. The signed difference is A3 minus D N0, not a margin test. All other margin comparisons are point estimates only, not hypothesis tests.

| Case | D | Relation |
| --- | --- | --- |
| baseline N0 | 0.0660958417617 | above |
| baseline N1 | 0.0415026954462 | below |
| A3 GT baseline_v3 (separate prediction source) | 0.0661378365171 | above |
| gt_v2 | 0.0448879670483 | below |
| min of 17 GT perturbations | 0.0448879670483 | below |
| max of 17 GT perturbations | 0.0764854071781 | above |
| A3 GT baseline_v3 minus D N0 | 4.19947553585e-05 | not applicable |

## 3. Uncertainty: ddof sensitivity

Original population SD and RSS remain published values. For each component other than phantom sampling, u1 = u0 sqrt(n/(n-1)). Phantom sampling remains fixed. RSS assumes independent components; the ddof=1 result is sensitivity only.

| Component | n | ddof=0 | ddof=1 sensitivity |
| --- | --- | --- | --- |
| phantom_sampling | 10000 | 0.0474946195722 | 0.0474946195722 |
| training_seeds | 3 | 0.00135846191842 | 0.00166376926756 |
| ground_truth | 17 | 0.00698542155074 | 0.00720040772329 |
| gain_N0_N1 | 2 | 0.0122965731577 | 0.0173899805304 |
| gain_bias | 21 | 0.0179002452183 | 0.018342293145 |
| calibration | 4 | 0.0277675768827 | 0.032063235976 |
| repeatability_primary | 200 | 0.000213119280988 | 0.000213654085545 |

| Combined metric | Value |
| --- | --- |
| u_c_ddof0_published | 0.059574228131 |
| U_k2_ddof0_published | 0.119148456262 |
| u_c_ddof1_sensitivity | 0.0630658447803 |
| U_k2_ddof1_sensitivity | 0.126131689561 |

## 4. Frozen primary contrasts

95% CI and two-sided sign-flip p copied from original D resume_001. P-values are unadjusted. Mask N1 is not generalized to superiority across scopes.

| Scope | Variant | D | Percentile CI | BCa CI | Stratified CI | Sign-flip p |
| --- | --- | --- | --- | --- | --- | --- |
| level | N0 | 0.0660958417617 | [-0.0418283188727, 0.165176963259] | [-0.0514180225296, 0.159235607303] | [-0.0275147399238, 0.158365478803] | 0.230567932129 |
| level | N1 | 0.0415026954462 | [-0.0466189481311, 0.1186114806] | [-0.0556002889595, 0.112464146759] | [-0.0346666047718, 0.117478409598] | 0.347385406494 |
| mask | N0 | 0.030587940366 | [-0.0447872702015, 0.0965588687718] | [-0.0539844606529, 0.0905770766175] | [-0.0316336264361, 0.0917396505927] | 0.408604621887 |
| mask | N1 | 0.0527031737547 | [0.00305970077742, 0.0992803434858] | [0.00247266854002, 0.0985668091793] | [0.0112823927222, 0.096185327473] | 0.0445899963379 |

## 5. Descriptive level rankings

Source: `04_runs/EAG_REV3_C_eval/model_summary.csv`. Rank by unrounded mean KTC, separately by variant. Ties share rank. No model selection.

### N0

| Rank | Model | Mean KTC | Runs |
| --- | --- | --- | --- |
| 1 | GACA | 0.574362787676 | 3 |
| 2 | NM | 0.566877238431 | 3 |
| 3 | AMP | 0.565572957174 | 3 |
| 4 | GA | 0.562446578919 | 3 |
| 5 | S-CA | 0.557178403418 | 3 |
| 6 | S-T | 0.519794967911 | 3 |
| 7 | classical | 0.491082561656 | 1 |
| 8 | S-B | 0.491036771275 | 3 |
| 9 | LC | 0.489682620772 | 3 |
| 10 | PA | 0.485209895127 | 3 |
| 11 | IMP | 0.412330145203 | 3 |

### N1

| Rank | Model | Mean KTC | Runs |
| --- | --- | --- | --- |
| 1 | NM | 0.575454421245 | 3 |
| 2 | AMP | 0.565684714781 | 3 |
| 3 | GACA | 0.555919428993 | 3 |
| 4 | GA | 0.553718880655 | 3 |
| 5 | PA | 0.543931500249 | 3 |
| 6 | S-T | 0.537422318373 | 3 |
| 7 | S-B | 0.535315833481 | 3 |
| 8 | S-CA | 0.53276705277 | 3 |
| 9 | LC | 0.51289560639 | 3 |
| 10 | classical | 0.491264357323 | 1 |
| 11 | IMP | 0.439649896026 | 3 |

## 6. Archive inventory

The completed HF2 checkpoint ACTIVE.lock, if retained, is included unchanged after live process and completion checks. Every requested script and every file recursively under the four requested directories is listed with SHA-256 and byte count in `supplement.csv` (section `6_archive`). D includes all snapshots, including resume_001. No archive is created and no original file is changed.

| Archive scope | Files | SHA-256 (individual script; directories use per-file inventory) |
| --- | --- | --- |
| 03_scripts/45a_rev3_d_supplement_hf1.py | 1 | 229788d2468e2e3177cb151270da0ad7ab6468e0cb3599d1b3cf96b5f80496bd |
| 03_scripts/45_rev3_d_supplement.py | 1 | c7bf2809afdb9be6f82ea738a740ff2e22394a330dea144d0be2a872d45197f8 |
| 03_scripts/39a_rev3_evaluate.py | 1 | 78676111e3425316a27109e81c71aec6d18ceed8ef4626c39754f816dd40cf84 |
| 03_scripts/40_rev3_stats.py | 1 | f34c56fe59a6712d58e6a53b42b15ad1aedf74fa30374c94fb861f96d45fd563 |
| 03_scripts/40a_rev3_uncertainty_hf1.py | 1 | 1e0b1f5b85cfff384d3bd4a202c532a73a44e56048e9b8ad17ad6a45aaf90104 |
| 03_scripts/40b_rev3_uncertainty_hf2.py | 1 | 9fe5df5617b62948f91838bf833ae309af64ccb5a08210c3fb0f3b4436297f26 |
| 03_scripts/45b_rev3_d_supplement_hf2.py | 1 | 10841f4081b1802c7ee7ff26bf72398c65da982afebd41e6c7697802241add6c |
| 04_runs/EAG_REV3_C_eval | 22061 | See supplement.csv |
| 04_runs/EAG_REV3_D_stats | 48 | See supplement.csv |
| 04_runs/EAG_REV3_D_uncertainty_HF2 | 22 | See supplement.csv |
| 04_runs/EAG_REV3_D_uncertainty_HF2_checkpoints | 69 | See supplement.csv |

Total files: 22207. Original provenance output SHA checks: 22127. Checkpoint files are inventoried; this does not independently validate their internal scientific content.

See `NUMBER_TRACE.md` for exact sources, SHA-256, and derivations.

## Mandatory conclusion

Dấu và độ lớn của S-CA - classical không được xác định chắc chắn; không tuyên bố vượt trội.

The sign and magnitude of S-CA - classical are not established with certainty; no superiority is claimed.

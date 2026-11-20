# REV1-D2: current-electrode contact fault detector

## Scope and provenance
- Simulation-only, post hoc REV1 analysis; no sealed data accessed.
- Input data, fault-electrode assignment, severities, FEM geometry, model and Classical scorer match frozen REV1-D E4.
- A/B/C are reused from SHA-verified E4 score archives; E is an end-to-end prediction.
- All detection hyperparameters fixed a priori. Threshold estimated from clean V2 samples 1–500 only.
- D2 candidates are current-carrying odd electrodes only. Measuring-only even faults cannot be correctly localized by this detector.
- Director A1 approved on 2026-11-18: S-CA inference only uses frozen CUDA AMP FP16 batch-32.

## Detector
- Frozen threshold T (99th percentile, clean train): **10.6352782585**.
- f_e = median_{Ch(e)} |norm_p1(U,Uref)| / median_{500 clean} (median_{Ch(e)} |norm_p1(U,Uref)|).
- Ch(e) includes all globally on-current channels for injections where e carries current, regardless of the measuring electrode.
- Flag argmax_e f_e only when max_e f_e > T.

## Rates by severity and true fault role
| severity | role | n_samples | flag_rate | correct_localisation_rate | correct_given_flag_rate | n_flagged | n_correct | clean_false_alarm_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | current | 95 | 0.9579 | 0.9579 | 1.0000 | 91 | 91 | 0.0000 |
| 1 | measuring_only | 105 | 0.0095 | 0.0000 | 0.0000 | 1 | 0 | 0.0095 |
| 1e-2 | current | 95 | 0.7895 | 0.7895 | 1.0000 | 75 | 75 | 0.0000 |
| 1e-2 | measuring_only | 105 | 0.0095 | 0.0000 | 0.0000 | 1 | 0 | 0.0095 |

## KTC by condition, model, severity and role
| model | severity | role | condition | mean_ktc | n_samples |
| --- | --- | --- | --- | --- | --- |
| S-CA | 1 | current | A | 0.8575 | 95 |
| S-CA | 1 | current | B | 0.2291 | 95 |
| S-CA | 1 | current | C | 0.8436 | 95 |
| S-CA | 1 | current | E | 0.8231 | 95 |
| S-CA | 1 | measuring_only | A | 0.8487 | 105 |
| S-CA | 1 | measuring_only | B | 0.8424 | 105 |
| S-CA | 1 | measuring_only | C | 0.8427 | 105 |
| S-CA | 1 | measuring_only | E | 0.8422 | 105 |
| S-CA | 1e-2 | current | A | 0.8575 | 95 |
| S-CA | 1e-2 | current | B | 0.8517 | 95 |
| S-CA | 1e-2 | current | C | 0.8442 | 95 |
| S-CA | 1e-2 | current | E | 0.8489 | 95 |
| S-CA | 1e-2 | measuring_only | A | 0.8487 | 105 |
| S-CA | 1e-2 | measuring_only | B | 0.8475 | 105 |
| S-CA | 1e-2 | measuring_only | C | 0.8451 | 105 |
| S-CA | 1e-2 | measuring_only | E | 0.8473 | 105 |
| classical | 1 | current | A | 0.6033 | 95 |
| classical | 1 | current | B | 0.0940 | 95 |
| classical | 1 | current | C | 0.5991 | 95 |
| classical | 1 | current | E | 0.5850 | 95 |
| classical | 1 | measuring_only | A | 0.6035 | 105 |
| classical | 1 | measuring_only | B | 0.6033 | 105 |
| classical | 1 | measuring_only | C | 0.5985 | 105 |
| classical | 1 | measuring_only | E | 0.6031 | 105 |
| classical | 1e-2 | current | A | 0.6033 | 95 |
| classical | 1e-2 | current | B | 0.6017 | 95 |
| classical | 1e-2 | current | C | 0.5988 | 95 |
| classical | 1e-2 | current | E | 0.6012 | 95 |
| classical | 1e-2 | measuring_only | A | 0.6035 | 105 |
| classical | 1e-2 | measuring_only | B | 0.6036 | 105 |
| classical | 1e-2 | measuring_only | C | 0.5983 | 105 |
| classical | 1e-2 | measuring_only | E | 0.6034 | 105 |

## Paired sample bootstrap (10,000 draws, seed 42)
| model | severity | role | contrast | delta_ktc | ci95_low | ci95_high | n_samples | resamples | resample_unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S-CA | 1 | current | E-B | 0.5940 | 0.5501 | 0.6370 | 95 | 10000 | paired_sim_sample |
| S-CA | 1 | current | E-C | -0.0204 | -0.0422 | -0.0039 | 95 | 10000 | paired_sim_sample |
| S-CA | 1 | measuring_only | E-B | -0.0002 | -0.0006 | 0.0000 | 105 | 10000 | paired_sim_sample |
| S-CA | 1 | measuring_only | E-C | -0.0006 | -0.0049 | 0.0043 | 105 | 10000 | paired_sim_sample |
| S-CA | 1e-2 | current | E-B | -0.0027 | -0.0071 | 0.0021 | 95 | 10000 | paired_sim_sample |
| S-CA | 1e-2 | current | E-C | 0.0047 | 0.0024 | 0.0073 | 95 | 10000 | paired_sim_sample |
| S-CA | 1e-2 | measuring_only | E-B | -0.0002 | -0.0006 | 0.0000 | 105 | 10000 | paired_sim_sample |
| S-CA | 1e-2 | measuring_only | E-C | 0.0022 | 0.0001 | 0.0043 | 105 | 10000 | paired_sim_sample |
| classical | 1 | current | E-B | 0.4909 | 0.4485 | 0.5320 | 95 | 10000 | paired_sim_sample |
| classical | 1 | current | E-C | -0.0141 | -0.0328 | -0.0012 | 95 | 10000 | paired_sim_sample |
| classical | 1 | measuring_only | E-B | -0.0002 | -0.0005 | 0.0000 | 105 | 10000 | paired_sim_sample |
| classical | 1 | measuring_only | E-C | 0.0046 | 0.0012 | 0.0094 | 105 | 10000 | paired_sim_sample |
| classical | 1e-2 | current | E-B | -0.0006 | -0.0104 | 0.0121 | 95 | 10000 | paired_sim_sample |
| classical | 1e-2 | current | E-C | 0.0023 | 0.0007 | 0.0042 | 95 | 10000 | paired_sim_sample |
| classical | 1e-2 | measuring_only | E-B | -0.0002 | -0.0005 | 0.0000 | 105 | 10000 | paired_sim_sample |
| classical | 1e-2 | measuring_only | E-C | 0.0050 | 0.0016 | 0.0098 | 105 | 10000 | paired_sim_sample |

## B-replay gate
- 400 recomputations; maximum score difference 1.11022302463e-16; required <1e-9.
- All S-CA B and E predictions computed on CUDA AMP FP16 batch32. Detector/FEM/Classical/KTC/bootstrap remain CPU.

## Interpretation caveats
- C is oracle removal; E uses automatically predicted electrode only when flagged.
- Measuring-only electrodes are not localizable by this 16-candidate detector. Report correct localization unconditionally (per true fault) and conditional on flags separately.
- Multiple KTC observations on the same simulated sample are paired; bootstrap unit is sample ID.
- This exploratory run does not alter preregistration, frozen REV1-D outputs, or confirmatory sealed analysis.

# REV3-E | 16-electrode second-protocol audit

**Analysis:** Read-only. REAL01 cases 01–22 only; REAL02 cases 01–79.
**No training, scoring, sealed EvaluationData, or prohibited REAL01 cases were accessed.**

## Protocol comparison

| Dataset | Cases audited | Cases with 208-channel voltage | Cases with explicit decoded injections | Cases with complete E2–E16 → E1 sink family | Cases with dimension-compatible candidate voltage |
|---|---:|---:|---:|---:|---:|
| REAL01 | 22 | 22 | 0 | 0 | 0 |
| REAL02 | 79 | 79 | 0 | 0 | 0 |

| Source | Electrode count | Injection patterns | Voltage measurements/pattern | Total channels | E1 sink-family patterns | Complete common-sink family |
|---|---:|---:|---:|---:|---:|---|
| X1/X2 `protocol16.mat` | 16 | 16 | 13 | 208 | 1 | False |

X1/X2 injection pairs (ordered source, sink): `E2→E1, E3→E2, E4→E3, E5→E4, E6→E5, E7→E6, E8→E7, E9→E8, E10→E9, E11→E10, E12→E11, E13→E12, E14→E13, E15→E14, E16→E15, E1→E16`.
The X1/X2 protocol stores `inj_pairs` (16×2) and `meas_pairs` (16×13×2). The voltage ordering is injection-major with 13 measurements for each of 16 injections.

## Interpretation

No complete E2–E16 → E1 common-sink injection family was identified in the audited REAL01/REAL02 case fields. The only explicitly verified X1/X2 protocol is 16 adjacent current patterns × 13 adjacent voltage measurements (208 channels), not a common-sink protocol. Therefore a second-protocol common-sink test is not supported by the audited stored evidence. This does not exclude additional, unprovided acquisition files.

A stored 208-element vector does **not**, by itself, prove an independent common-sink acquisition. A complete common-sink family requires 15 distinct source electrodes (E2–E16), each paired with sink E1 and an identifiable corresponding voltage channel mapping.

## Voltage vectors

- REAL01: each permitted `v_diff_clean` matches the corresponding first-22 column of `V_diff_Practical_208` (208 rows × 35 total columns). Only columns 1–22 were decoded. X2 constructs `vi = vh + v_diff_clean`.
- REAL02: `vh_clean` and `vi_clean` contain 208 values. The difference is `vi_clean − vh_clean`. Any stored `v_diff_clean` is checked against that difference.

## Stored protocol field metadata

The machine-readable `fields.csv` contains **every enumerated field** with file, field name, stored shape, dtype and format for all 101 case files, plus X1 protocol and the table. `protocol_candidates.csv` records every identified current/measurement-pattern candidate and decoded injection pair when possible.

## Common-sink candidate fields

No complete E1 common-sink pattern family was identified in the audited case files.

A matrix of ordered pairs without signed currents assumes the first column is the source and the second is the sink. Dimension-compatible voltage fields do not establish a current-to-voltage acquisition mapping.

| Dataset | Text field | Recorded value | Case count |
|---|---|---|---:|
| REAL02 | `protocol` | `adjacent_current_adjacent_voltage` | 79 |
| REAL02 | `voltage_order` | `EIDORS AD/AD 208-channel order; no_meas_current; no_rotate_meas` | 79 |

## Provenance and limitations

- Frozen X1 provenance and all 101 real input hashes were verified before the audit.
- X1/X2 protocol attribution follows `read_protocol()`, `real01_case()`, `real02_case()` and the selective MAT5 reader in the attached `21_x2_common.py`.
- Named protocol metadata, matrix-derived injection pairs and individual voltage vectors are reported separately. Without direct current-pattern metadata, the acquisition protocol cannot be independently established from voltage dimensionality alone.
- `fields.csv` is exhaustive for top-level MAT5 variables and visible HDF5 fields. Internal `#refs#` MATLAB HDF5 object storage is excluded.

- Field records: 3966. Candidate records: 518. Voltage comparisons: 101.

**Scientific status:** descriptive protocol audit, not a reconstruction test.

# REV3-D N1 gain-debias sensitivity

Post hoc oracle correction, not deployable. No model selection or change to published uncertainty (u_c = 0.0596). S3 contains FEM reference-scale offset.

Frozen N0 D = 0.0660958417617. No preference between N0 and N1 is selected.

| Scenario | S-CA | Classical | D | Percentile 95% CI | BCa 95% CI | Stratified 95% CI | Relation to 0.05 |
|---|---:|---:|---:|---|---|---|---|
| baseline_N1 | 0.53276705277 | 0.491264357323 | 0.0415026954462 | [-0.0466189481311, 0.1186114806] | [-0.0556002889595, 0.112464146759] | [-0.0346666047718, 0.117478409598] | below |
| S1 | 0.543257873338 | 0.490361203412 | 0.0528966699261 | [-0.0363624148806, 0.131011568087] | [-0.0446852421444, 0.124630239768] | [-0.0226728036552, 0.128671824789] | above |
| S2 | 0.543346680021 | 0.490361203412 | 0.0529854766095 | [-0.0363386836402, 0.131217844771] | [-0.0446485198545, 0.124650573429] | [-0.0226249387756, 0.128843967066] | above |
| S3 | 0.425167328885 | 0.482816609957 | -0.0576492810721 | [-0.160421564619, 0.0385878783884] | [-0.167108602132, 0.0333299560907] | [-0.148837042583, 0.0288153603427] | below |

Per-phantom and per-seed data: `per_phantom.csv`, `per_seed_scores.csv`. Calibration coefficients: `calibration_parameters.csv`. No superiority claim.

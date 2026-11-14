# G4′ AMENDMENT 1 — 2026-11-11 (written before any access to `EvaluationData*`)
Primary endpoint, candidate (S-CA, 3 seeds, R1 `r1_frozen_params_S.json`), success threshold and comparators S-B, S-T, classical: unchanged.

## Added (secondary, descriptive only)
1. Pilot configurations, to measure the scale-up effect on independent data: B0 + R1 (V1 moments, `r1_frozen_params.json` from D2) and
   M1 + R1 (V1 moments; a, b from all 4 dev phantoms, computed and hashed before sealed access by the same rule as D2).
2. Data files (names known from `SHA256_MANIFEST.txt`, not opened): `EvaluationData/.../evaluation_datasets/level{1..7}/{ref,data1..3}.mat`
   (as released to challenge participants) is used for the primary endpoint; `EvaluationData_full/.../evaluation_datasets/...` is used for
   arbitrary masks **only if** it contains all 2356 channels for every phantom and agrees with `EvaluationData` on the channels retained at
   each level (max |Δ| ≤ 1e-12). If so, the arbitrary-mask battery (168 unique masks) covers all 21 phantoms; otherwise only the 3 level-1 phantoms.
3. Classical on arbitrary masks: the 3 level-1 phantoms only (run time).
4. Level-specific measurement rule: the official KTC removal for level L (electrodes 1 … 2(L−1)) via the physical mask; values of removed
   channels are never used. Reference = Uelref of that level's `ref.mat`.

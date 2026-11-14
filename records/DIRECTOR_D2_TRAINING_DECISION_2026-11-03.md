# DIRECTOR DECISION — D2 training arms → evaluation gate — 2026-11-03
Verified on disk (read-only): all three arms `D2T_HARD_PASS`, 150/150 epochs; prereg `06_prereg/D2_PREREG_V1.md` 31e4fdf0…8c58 unchanged;
B0 `best.pt` e7f34333…cde1 unchanged.

| Arm | best epoch | val best (13 val masks, 600 val samples) | best.pt SHA256 |
|---|---|---|---|
| B0 (frozen) | 136 | 0.7098539 | e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1 |
| T1 | 136 | 0.7023856 | b856cf509513e07777155c4e1b2e55437dcfc044e2fc3ca0f9ed95746d6ec5fd |
| T2 | 148 | 0.6725626 | 3c39ed59c693417fa2e4507e3351cde913297146c4c191a03a47d69ad939fb5c |
| T3 | 136 | 0.6650413 | b81fb03ca66a6420dcbb092e906ecdb51d6ed8471db5233838b08ac49dbb925c |
Val is the checkpoint-selection set: used only for the preregistered eligibility rule (≥ 0.65), never as a performance comparison.
Descriptive note: removing the 284 on-current channels costs little on sim (−0.007); gain augmentation costs ≈ −0.04.

## Answers
A. T1, T2, T3: **ACCEPT = training complete + checkpoint audit pass**; scientific acceptance only through `12b` (D2 prereg §3–4).
B. Official checkpoints: `best.pt` of each arm (table above), frozen.
C. Comparative evaluation = the already preregistered `12b_d2_evaluate.py` (script b5e8efc5…2b25), no change:
   sim battery (196 masks, 168 unique) on the frozen S08 first-200 test IDs; G2 / G3(a′) rules; dev 4 phantoms × 7 levels × {R0, R1};
   fixed eligibility / dev criterion (≥ 0.6964901) / tie-break. Dev n = 4: no inferential statistics.
   **Deviation D-13 (Director error in the prereg wording):** the prereg says the S06 battery uses "the same 200 test IDs"; S06 actually
   scored 600 test IDs. B0 gate values remain the frozen Block C values (600 IDs) for eligibility. For a matched descriptive comparison the
   Director will compute B0 on the same 200 IDs from `scores_unique.parquet` (no recomputation, no effect on the decision rule).
D. Separate frozen-artefact audit: not required; `12b` hashes every input and HARD_STOPs on B0 identity (28/28 R0, 28/28 R1 vs D1b).
E. Sealed evaluation: **not authorized.** No `EvaluationData*`, no `SIM_KTC32_V2`.
F. M0b has no retrospective effect on T1–T3. Contact-drift augmentation is a separate Phase M experiment with its own prereg after `12b`.

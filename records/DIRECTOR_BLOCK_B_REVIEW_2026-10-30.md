# DIRECTOR BLOCK B REVIEW — EIT_EAG (2026-10-30)
Reviewed read-only from disk. `05_reports/BLOCK_B_report.md` SHA256 = `93af95d37e8a2eb01f05f6bcad3340d211a79e687aed39c586a6816937221bc2` — **MATCH**.

## A. Executive summary
Block B is technically complete and numerically sound. S08 covers 200 × 196 = 39 200 rows (168 unique masks, 33 600 unique rows); the S01 pre-check reproduced 8/8 official scores (max |Δ| 5.55e-17 with the official scorer, 3.33e-16 with the FFT scorer). G2 (seed 42, single-seed under D-4) passed earlier in S06 (full-data mean 0.841, ρ = −0.487). No result needs to be recomputed.
Two exceptions were not foreseen by the handoff and are approved below: the M121 zero-valid fallback (D-6) and the FFT scorer (D-7). The report itself is incomplete as a Block B report (S04/S05/S06 sections, wall times, registry and number trace missing) and misdescribes D-5. These are documentation gaps only.
**Decision: CONDITIONAL APPROVE. No S08 rerun.**

## B. Evidence verification
| # | Requirement | Observed | Evidence | Status |
|---|---|---|---|---|
| 1 | H1–H5, H3 Δ (S06) | H3 mean 0.7098539306264502, Δ = 0.0; H4 noise = none; H5 PASS | `04_runs/EAG_S06_eval_seed42/provenance.json` keys `h3_delta`, `h4_noise`, `h5` | PASS (not restated in Block B report) |
| 2 | Duplicate-mask accounting | 168 unique; 28 duplicate IDs = 27 k = 0 copies of M001 + M041 → M037 | `04_runs/EAG_S06_eval_seed42/mask_unique_map.csv` | PASS |
| 3 | G2 single-seed | mean 0.840855966 [0.8343, 0.8474]; ρ = −0.487337873; p < 0.01 (reported as 0); D-4 wording present | `04_runs/EAG_S06_eval_seed42/G2_report.md`, `provenance.json` key `g2` | PASS on seed 42 — not a final 3-seed gate (seeds cancelled, D-4) |
| 4 | S08 completeness | 196 shards, all `computed/first_run`; 39 200 / 33 600 rows; summary status `S08_COMPLETE_NO_SCORE_GATE` | `04_runs/EAG_S08_classical/shard_log.csv`, `summary.json` | PASS |
| 4b | Artifact SHAs | scores_long `fcf5ccfe…eceb`, scores_unique `c36cdca8…5f6f` match summary.json | `summary.json` keys `scores_long_sha256`, `scores_unique_sha256` | PASS |
| 5 | Official baseline fidelity | Pre-check 8/8: official scorer max Δ 5.55e-17; FFT scorer max Δ 3.33e-16 (tol 1e-9) | `S08_precheck_restored.log`, `S08_fast_precheck.log` | PASS |
| 6 | M121 fallback | M121 = family D, k = 8, E_off {1,5,9,…,29}: N_valid = 0, N_inj = 0; 200 fallbacks; mean 0.2435 | battery JSON; `zero_valid_execution_20261030T124533764846Z.json` | PASS technically; approved as D-6 (section C) |
| 7 | N-1(a)–(d) | All four present with sources | report §6; `S03a_parity_console.log`; `S08_N1_reference_norm.log` | PASS |
| 8 | D-2 / D-4 / D-5 | D-2 RUN_REGISTRY L35; D-4 update + D-5 L60–L61 | `RUN_REGISTRY.md` | Recorded — but report §5 says D-2 "not verified" and describes D-5 incorrectly |
| 9 | Rotation-serialization recovery | Aggregate-only string cast; 196 shards verified; scores not recomputed | `04_runs/EAG_S06_eval_seed42/rotation_serialization_amendment.json` | PASS (report says "requires review") |
| 10 | Crashes / reruns | Python runtime errors, KTCcircmesh `__spec__` repair (1), zero-valid stop; no shard recomputed | logs `S08_*`; `ktccircmesh_specguard_execution_*.json` (`source_files_modified: false`) | PASS, but counts per cause NOT REPORTED in report |
| 11 | Wall times | Shard writes span 2026-10-24 21:25 → 2026-10-30 12:45 UTC (includes pauses) | `shard_log.csv` | NOT REPORTED (net compute) |
| 12 | Block B report scope (handoff §8: S04, S05, S06+G2, S08, N-1, deviations, wall times) | Only S08 + N-1 | report | NOT REPORTED (S04/S05/S06) |
| 13 | RUN_REGISTRY rows for S04/S05/S06/S08 | absent | `RUN_REGISTRY.md` | NOT VERIFIED (Rule 5) |
| 14 | NUMBER_TRACE for Block B numbers | root trace has 0 S08 rows; S06 has a local trace | `NUMBER_TRACE.md`, `04_runs/EAG_S06_eval_seed42/NUMBER_TRACE.md` | NOT VERIFIED (Rule 5) |

## C. Deviations and exceptions
- **D-2** (A3 validator written after failure, threshold unchanged): recorded and accepted earlier. Closed.
- **D-4** (seeds 43/44 cancelled) and **D-5** (single-seed G3(a′), locked before G3): recorded correctly in RUN_REGISTRY. The Block B report must be corrected: D-5 is the gates amendment, not "frozen-input SHA checks".
- **D-6 — M121 zero-valid fallback: APPROVED.** With N_valid = 0 the regularised solution equals the prior mean (zero change); the reconstruction is exactly zero and Otsu2 is undefined on a constant image. "All background" is the segmentation of "no detected change", so the fallback is the correct limit of the method, not a tuning choice. It was triggered only for exactly-zero images (200/200, M121 only). Keep all 200 rows in all analyses.
- **D-7 — FFT scorer: APPROVED (retrospectively).** The handoff (§3) required the official scorer. The FFT launcher reproduced the 8 S01 scores (max Δ 3.33e-16) and 40 committed official scores (max Δ 2.78e-16; `fast_scorer_audit.json`), with the vendor scorer unchanged. The difference is at machine precision. The report must state which shards were scored by which scorer.
- **D-8 — runtime module-spec guard:** operational only, no numerical effect (`source_files_modified: false`). Record.
- Rotation recovery and reruns: accepted; no score was recomputed.

## D. N-1 verification
(a) Conventions stated correctly: generation = unit circle (`Node.Coordinate`); P10/P11 = vendor solver, metres (`g`); ratio ≈ 8.6957 = 1/0.115.
(b) Unaligned discrepancy: homogeneous 2.065e-4 (L2), max over 5 samples 2.087e-4 (L2) / 1.873e-4 (L∞). Correctly separated from the aligned parity 8.22e-10, which only proves the two codes agree when given the same geometry.
(c) 0.0209 % vs the P3 lower bound 0.02 % (ratio 1.04): the geometry mismatch is at the level of the smallest training noise, i.e. below the noise the network is trained to tolerate on most samples. Correctly framed as a coefficient comparison.
(d) ‖Uref_sim‖/‖Uelref‖ = 1.0746: sim and real reference magnitudes agree within 7.5 %, so the real-reference noise model in P10 is on the right scale.
Meaning: the mismatch changes electrode-boundary terms only (2-D interior Laplace is scale-invariant); its size (~2e-4) is negligible for the conclusions of the pilot. **N-1: PASS.**

## E. Remaining issues (documentation only)
1. Block B report lacks S04, S05, S06 (+ G2 line) sections, wall times, and per-cause crash counts.
2. D-5 misdescribed; D-2 and rotation recovery marked "requires review" although evidence exists.
3. D-6, D-7, D-8 not yet in RUN_REGISTRY; which shards used the FFT scorer not stated.
4. RUN_REGISTRY rows and root NUMBER_TRACE entries for S04/S05/S06/S08 missing.
Notes for Block C (not conditions):
- B0 (600 samples) and classical (first 200) full-data means are not comparable as reported (0.841 vs 0.604); any comparison must use the same 200 IDs.
- An all-background prediction scores 0.24 on average (M121, range 0.0006–0.65): the KTC score has a non-zero floor. Report it when interpreting low scores.
- M121 is a substantive H2 example: losing 8 dispersed electrodes (every fourth, including all hubs) removes all 76 injections, while 8 contiguous electrodes keep 968–1012 measurements.

## F. Director decision
**CONDITIONAL APPROVE. S08 is not rerun.** Block C may start after the closure addendum below is filed (documentation only, no computation):
- `05_reports/BLOCK_B_closure_addendum.md` covering E1–E4 (S04/S05/S06 summaries with paths, G2 line, corrected D-2/D-5 text, D-6/D-7/D-8, scorer per shard, wall times or "not available" with reason, crash counts).
- RUN_REGISTRY rows for EAG_S04_oed, EAG_S05_B0_seed42, EAG_S06_eval_seed42, EAG_S08_classical, and D-6, D-7, D-8.
- Root NUMBER_TRACE entries for every number in the Block B report (or a pointer row per run to its local trace with SHA).

## G. Final handoff statement
Block B of EIT_EAG (OED descriptors, single-seed B0 training, simulation-test evaluation and the classical KTC baseline) is complete and numerically verified against the official KTC pipeline. The classical baseline reproduced the S01 reference scores to within 3.3e-16 and covers 200 test samples × 196 masks. Two unplanned exceptions were approved: an all-background segmentation for the single mask with no valid measurements (M121, D-6), and an FFT-based scorer shown to match the official scorer to machine precision (D-7). The geometry-convention difference between simulation and reconstruction (N-1) is about 2 × 10⁻⁴ relative and does not affect the pilot conclusions. Block B is conditionally approved; Block C starts after a documentation-only closure addendum.

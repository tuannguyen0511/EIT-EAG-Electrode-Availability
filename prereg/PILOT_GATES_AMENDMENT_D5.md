# PILOT_GATES_AMENDMENT_D5 — single-seed G3 (2026-10-24 22:10)

Supersedes the seed-dependent parts of G3 in `PILOT_GATES_V1.md` (SHA256 ff6811f0…5153, unchanged and still read-only).
Written BEFORE any G3 quantity was computed (Director checked on disk: no S07/G3 output exists; G2 report states "G3/G4 not computed").

## Reason
PI decision (2026-10-24): seeds 43 and 44 are CANCELLED for the pilot (D-4 is updated from "pending" to "cancelled").
Original G3(a) needs the spread across 3 seeds and cannot be computed. It is replaced by a test that uses only seed 42.
Limitation (to be stated in any report): G3(a′) measures sampling uncertainty over test samples, not training-seed variability.

## Data
`04_runs/EAG_S06_eval_seed42/scores_unique.parquet` (one row per test sample × unique physical mask), seed 42 only.

## G3(a′) — location effect at fixed k (replaces G3(a))
For each k ∈ {6, 8, 10}:
1. For every test sample, average its scores within each family (C, D, P, R) → 4 values per sample.
2. Friedman test across the 4 families with samples as blocks → p_k.
3. Effect size: range_k = max − min of the 4 family means (over all 600 samples), with a 95 % cluster-bootstrap CI over samples (10 000 resamples, seed 20261024).
Holm correction over the three p_k (m = 3).
**G3(a′) passes** if, for at least 2 of the 3 k values: p_Holm < 0.01 **and** range_k ≥ 0.02 KTC points.
(0.02 is fixed a priori by the Director as a minimal meaningful difference, ≈ 2.4 % of the seed-42 full-data mean 0.841.)

## G3(b) — unchanged except the unit
Same models, standardisation, ML fit, LRT, Holm (m = 2), ΔR²_marginal ≥ 0.05 as in `PILOT_GATES_V1.md`.
Unit of analysis: score of each (test sample × unique physical mask) for seed 42 (no averaging over seeds).

## G3 overall
G3 = G3(a′) AND G3(b). GO / PIVOT / STOP rules in `PILOT_GATES_V1.md` are unchanged.

## Record
Engineer: record SHA256 of this file in RUN_REGISTRY.md as deviation **D-5**, and update D-4 to "seeds 43/44 cancelled for the pilot (PI, 2026-10-24)".
Do not edit `PILOT_GATES_V1.md`.

# PILOT_GATES_AMENDMENT_D9 — OED_A scale in G3(b) (2026-10-30 22:30)

Written BEFORE any G3 quantity was computed (Director checked on disk: no G3/S07 output exists).
Does not modify `PILOT_GATES_V1.md` or `PILOT_GATES_AMENDMENT_D5.md`; it refines one input of G3(b).

## Reason (FACT, `04_runs/EAG_S04_oed/oed_battery_v1.parquet`, SHA256 856c4411…19e2)
OED_A = tr Γ_post(M) / tr Γ_post(full) ranges from 1.0 to about 29 for all masks except M121 (N_valid = 0), where OED_A = 463.5.
On the raw scale, z-scoring leaves M121 as a single extreme leverage point (200 rows), so the OED_A coefficient would be decided
by one mask. OED_A is a ratio of variances; its natural scale is logarithmic, which is also the scale of OED_D
(a log-determinant difference, 0 to 427.9).

## Change
In G3(b), the descriptor "OED_A" enters as **log(OED_A)** (natural log), then z-scored. OED_D is unchanged (already logarithmic).
Everything else in G3(b) is unchanged: models, ML fit, LRT, Holm (m = 2), ΔR²_marginal ≥ 0.05, unit of analysis (D5).

## Pre-specified sensitivity (EXPLORATORY, reported, never used for the decision)
S-a: G3(a′) and G3(b) repeated without M121.
S-b: G3(b) with raw (not log) OED_A.

## Record
Engineer: record SHA256 of this file in RUN_REGISTRY.md as deviation **D-9**.

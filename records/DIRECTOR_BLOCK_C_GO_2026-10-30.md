# EIT_EAG — Director: GO Block C (G3, G4, go/no-go) — 2026-10-30
Complete specification. No questions are needed. No Deep Research (Rule 12).

## 0. Preconditions (check first; stop if any fails)
1. Block B documentation closure finished: `05_reports/BLOCK_B_closure_addendum.md` exists and its final status line is
   `DOCUMENTATION CLOSURE COMPLETE`. Quote its SHA256.
2. Frozen SHA256 (read-only):
   | File | SHA256 |
   |---|---|
   | `06_prereg/PILOT_GATES_V1.md` | ff6811f050c5c927bf1d39a5bdfee8549f2f5aa9a76178dde76fc3b73cf75153 |
   | `06_prereg/PILOT_GATES_AMENDMENT_D5.md` | 75b5482789264c40cd1b20745dd6f7e07d1c2aa902819e26106bfa66672190ae |
   | `06_prereg/PILOT_GATES_AMENDMENT_D9.md` | (compute; record as D-9 in RUN_REGISTRY before any analysis) |
   | `04_runs/EAG_S06_eval_seed42/scores_unique.parquet` (B0, seed 42) | b8614c09ce0a5ef058ad75a988f49884ac6e04a232c7c0173137c981ff8b67cb |
   | `04_runs/EAG_S08_classical/scores_unique.parquet` | c36cdca8a5617136a2df4961bb4f363603048c5f3912a9ad22bd1d26779d5f6f |
   | `04_runs/EAG_S04_oed/oed_battery_v1.parquet` | 856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2 |
   | `04_runs/EAG_S01_audit/scores.csv` | 02c5ee838760b753de76b92660de94814fa556862691ffd7536e3352904f650c |
   | `04_runs/EAG_S05_B0_seed42/best.pt` | e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1 |
3. Sealed: `EvaluationData*` (21 phantoms) stays closed. V2 untouched. No training.

## 1. Step C1 — G3 (H2 signal), B0 seed 42
Script `03_scripts/07_h2_analysis.py` (self-contained; pandas, numpy, scipy, statsmodels). Run folder `04_runs/EAG_S07_G3/`.
Data: B0 `scores_unique.parquet` (one row per test sample × unique mask; 600 × 168 rows). Join OED by `canonical_mask_id` = `id`
in the OED table (columns: id, family, k, N_valid, N_inj, OED_A, OED_D). Family, k, N_valid from the canonical mask.
HARD: 100 800 rows after join; no missing OED; OED finite.

### G3(a′) — exactly as `PILOT_GATES_AMENDMENT_D5.md`
For k ∈ {6, 8, 10}: per sample, mean score within each family (C, D, P, R) → 600 × 4 table; Friedman test (blocks = samples) → p_k;
range_k = max − min of the 4 family means, 95 % cluster bootstrap CI over samples (10 000 resamples, seed 20261024).
Holm over the 3 p_k. PASS if ≥ 2 of 3 k have p_Holm < 0.01 AND range_k ≥ 0.02.

### G3(b) — as `PILOT_GATES_V1.md` with D5 unit and D9 scale
Rows: all 600 × 168. Baseline: `score ~ C(k) + N_valid_z + (1|sample)`. Extended: `+ OED_z`, run twice:
OED = log(OED_A) [D9] and OED = OED_D. z-scoring over the analysis rows. statsmodels MixedLM, `reml=False`.
LRT χ²(df = 1) → p; Holm over the two p (m = 2).
ΔR²_marginal (Nakagawa–Schielzeth): R²_m = Var(Xβ) / (Var(Xβ) + σ²_sample + σ²_residual), ΔR²_m = extended − baseline.
PASS if at least one descriptor has p_Holm < 0.01 AND ΔR²_m ≥ 0.05. Report β, SE, VIF (k dummies, N_valid, OED) — VIF report only.
If MixedLM fails to converge: report it, try `method=["lbfgs","bfgs","powell"]` in that order, report which converged. No other change.

### G3 overall = G3(a′) AND G3(b).

### Pre-specified EXPLORATORY analyses (label every table "EXPLORATORY"; never used for the decision)
E1 (D9 S-a): G3(a′) and G3(b) without M121.  E2 (D9 S-b): G3(b) with raw OED_A.
E3: G3(b) models with extra covariates N_inj_z and hub_loss = number of lost electrodes in {1, 9, 17, 25}.
E4: same G3(b) models on the classical baseline (S08 `scores_unique`, 200 × 168).
E5: paired comparison B0 vs classical on the SAME 200 test IDs (S08 IDs): mean per k and per family, paired difference with
    cluster bootstrap CI. Descriptive only.
E6: KTC floor: score of the all-background prediction (M121 classical rows) — report mean, median, range.

## 2. Step C2 — G4 (real sanity, P12), seed 42 only (D-4)
Script `03_scripts/09_g4_real_sanity.py` (self-contained; defines B0 model as in S06; imports only `03_scripts/ktc_vendor/`).
Run folder `04_runs/EAG_S09_G4/`.
HARD identity check before real data: reproduce B0 S06 scores for 3 test samples × 3 masks (M001, M061, M121) from
`04_runs/EAG_S06_eval_seed42/scores_long.parquet` with |Δ| ≤ 1e-9 (same preprocessing P1/P2, eval mode, no noise).
Real inputs (allowed in week 1): `01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/data1–4.mat` + `ref.mat`,
GT `.../GroundTruths/true1–4.mat`. P1 with U_ref = Uelref: ΔU = Uel − Uelref, s_i = max(|Uelref_i|, 0.05·max|Uelref|).
Masks: full data and official levels 2–7 (`official_mask`, S01 L247–L258; equals `mask_physical`, T2). Frame: Rule 11, no flips.
Score: official `KTCScoring.scoringFunction`.
Classical comparator: reuse `04_runs/EAG_S01_audit/scores.csv` (official P10 pipeline on the same phantoms) — do not recompute.
G4 rule (PILOT_GATES_V1): B0 mean over 4 phantoms at full data ≥ classical mean − 0.05.
Classical full-data mean from S01 = mean(0.6973853498331757, 0.766453725094399, 0.8535950652045055, 0.6685261209418513)
= 0.74647508 → threshold 0.69647508 (state the computation in the report).
Report levels 2–7 as a table (B0 vs classical), descriptive. Save a figure: GT | B0 | classical segmentation, 4 phantoms, full data and level 7.
n = 4: no inferential statistics.

## 3. Step C3 — Go/no-go report
`05_reports/BLOCK_C_GO_NOGO.md`:
1. Gate table: gate | gate text (quoted with file + line) | measured | PASS/FAIL —
   G1 (Block A), G2 (S06, single-seed), G3(a′), G3(b), G3, G4.
2. Decision suggested by the rules in `PILOT_GATES_V1.md` lines "Quyết định cuối tuần" (GO / PIVOT / STOP-DEBUG),
   labelled "suggested; Director decides". No re-analysis, no alternative models, no changed thresholds.
3. Exploratory section E1–E6, clearly separated.
4. Figures (≥ 300 dpi PNG): (i) B0 score vs k by family (mean ± 95 % CI over samples); (ii) score vs N_valid coloured by family;
   (iii) partial-residual plot of score vs log(OED_A) after C(k) and N_valid; (iv) G4 figure.
5. Deviations: D-4, D-5, D-9; any crash/rerun with cause.
6. RUN_REGISTRY rows (EAG_S07_G3, EAG_S09_G4) and NUMBER_TRACE entries for every number.

## 4. Stop
STOP after `BLOCK_C_GO_NOGO.md`. Do not start phase 2, do not open EvaluationData*, do not use V2.

# EIT_EAG — Director decision: S06 scope, evaluator spec, seed deviation (2026-10-23)

Status reviewed (read from disk): A-2 V2 COMPLETE (manifest 5844570…f6d0); S04 HARD PASS; S05 seed 42 HARD PASS
(best epoch 136, val mean KTC 0.7098539306264502, best.pt SHA256 e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1);
S06 preflight PASS (script 9898a9b3…412e).
S05 timing (history.csv): ~5 s/epoch training vs ~240 s/epoch validation scoring → 12.5 h per seed, ~98 % of it CPU scoring. GPU peak 608 MiB.

---

## 1. Seed scope — deviation D-4 (record verbatim in RUN_REGISTRY.md)

"D-4 (2026-10-23, PI decision): P8/P9 preregister seeds 42, 43, 44. At this stage only seed 42 is trained and evaluated.
Seeds 43 and 44 are PENDING, not cancelled. Consequences fixed in advance:
(i) G2 is evaluated on seed 42 only and reported as 'single-seed (1 of 3 preregistered)';
(ii) G3(a) needs the seed spread and is NOT EVALUABLE with one seed;
(iii) G3 = G3(a) AND G3(b), so G3 cannot PASS and the pilot cannot reach GO until seeds 43/44 are trained and evaluated;
(iv) any G3(b) computed on seed 42 alone is labelled INTERIM and is not a gate result."

Director recommendation to PI (not an instruction to the engineer): train seeds 43 and 44 now, both concurrently on the RTX 3090
(608 MiB each), with the P7 validation scoring parallelised over CPU processes. This changes run time only, not the protocol
(same metric, same 600 × 13 validation set, same selection rule). Expected: well under one night for both seeds.
The engineer must NOT start seeds 43/44 without a written PI/Director go.

## 2. S06 evaluator specification (seed 42)

### 2.1 Pre-test HARD checks (all must pass before any test MAT file is opened)
H1. Frozen SHAs: best.pt, split.csv, mask battery (bf71659b…93f7), KTCScoring, class weights, S05 script, S04 status.
H2. Model identity: the evaluator defines the B0 model inside the script (self-contained). Loading best.pt must give
    `missing_keys = [] and unexpected_keys = []`, and every tensor shape must match.
H3. **Validation reproduction**: run the evaluator's full inference path on the S05 validation set (600 val × 13 masks of
    val_masks_v1.json). Mean KTC must equal 0.7098539306264502 within |Δ| ≤ 1e-6. This proves the preprocessing (P1),
    input layout (P2), masking, noise handling, model and scoring are identical to S05. If |Δ| > 1e-6 → STOP, report.
H4. Noise at test: use exactly what S05 validation used (state it: none, or fixed-seed noise and its seed rule).
    If S05 validation used noise, test noise is deterministic per sample: seed = 10000 + sample_id, the same draw for
    all masks of that sample (so masks are compared on identical noise). Write the rule into the report before testing.
H5. Determinism: model.eval(), torch.no_grad(), cudnn.deterministic = True, cudnn.benchmark = False. Re-score 1 test
    sample × 3 masks twice → identical scores (run this AFTER H1–H4, it is the first test-data access).
Only after H1–H5 PASS: open the 600 test samples (IDs from split.csv, split == test, in split.csv order).

### 2.2 Scope and metrics
- 600 test samples × all 196 battery masks = 117 600 predictions. Every mask ID is evaluated, including duplicates.
- Primary metric: `KTCScoring.scoringFunction(gt, argmax_pred)` (Rule 7). Secondary: Dice for class 1 and class 2
  (define Dice = 1 when both GT and prediction are empty for that class; record how often this happens).

### 2.3 Duplicate / k = 0 handling (pre-specified now, before test access)
- For every mask compute `mask_hash` = SHA256 of the 2356-element boolean vector (injection-major order).
- Write `mask_unique_map.csv`: mask_id → mask_hash → canonical_mask_id (first mask_id in battery order with that hash).
- All rows are kept in the raw output. **Analyses (G2 and later G3) use unique physical masks only**
  (one row per sample × mask_hash, using the canonical ID). The full-data condition is the single canonical k = 0 mask.
- Report: number of unique hashes, which mask IDs are duplicates (also any k > 0 coincidences across families),
  and a check that duplicate IDs gave identical scores (they must; if not → STOP, determinism problem).

### 2.4 Output, provenance, resume
- Run folder: `04_runs/EAG_S06_eval_seed42/` (abort if it exists at a fresh start; resume rules below).
- One shard per mask_id: `shards/mask_<id>.parquet` (600 rows), written to a temp name then renamed.
  Columns: seed, sample_id, mask_id, mask_hash, canonical_mask_id, family, k, rotation, N_valid, N_inj,
  score_ktc, dice_1, dice_2, dice_1_empty, dice_2_empty.
- Resume: skip a shard only if it exists, loads, has 600 rows and its SHA256 is in `shard_log.csv`. Log every re-run.
- After all shards: `scores_long.parquet` (117 600 rows) + SHA256; `scores_unique.parquet` (deduplicated) + SHA256.
- Predictions: save argmax maps (uint8, compressed .npz) only for the first 20 test samples × all masks (figures).
- `provenance.json`: script SHA, checkpoint SHA, all input SHAs, torch/CUDA/GPU, determinism flags, H3 Δ, H4 rule,
  start/end time.
- NUMBER_TRACE.md: every reported number.

## 3. G2 (seed 42) — computation and reporting
- (a) Mean KTC on the canonical full-data mask over 600 test samples; also 95 % bootstrap CI over samples (10 000).
- (b) Spearman ρ between score_ktc and k on `scores_unique` (k = 0 included once per sample), with p-value.
  Supplementary only: cluster bootstrap over samples for ρ (10 000), because rows within a sample are not independent.
- Gate text: quote G2 from `06_prereg/PILOT_GATES_V1.md` with line numbers.
- Report line, exactly in this form:
  "G2 (single-seed, 1 of 3 preregistered; D-4): mean = …, ρ = …, p = … → PASS/FAIL on seed 42. Not a final gate result
  until seeds 43/44 are evaluated."
- If G2 fails on seed 42 → STOP (gates: STOP/DEBUG); do not run S08; report.

## 4. After S06
- If G2 (seed 42) passes: continue with S08 (classical baseline, P10: first 200 test samples in split.csv order × all
  196 masks, same shard/resume/provenance rules, folder `04_runs/EAG_S08_classical/`), including note N-1
  (coordinate convention: unit-circle generation vs metres in P10/P11; report max relative difference on Uref and
  5 samples). Then write `05_reports/BLOCK_B_report.md` and STOP.
- Do not compute G3 or G4 (Block C). Do not touch V2. Do not open EvaluationData*.

## 5. Final message format
1. H1–H5 results (H3 Δ value).
2. Duplicate-mask summary.
3. G2 line as in section 3.
4. S08 status and N-1 numbers.
5. Wall times. Deviations (D-4 + any new), crashes/reruns with reasons.

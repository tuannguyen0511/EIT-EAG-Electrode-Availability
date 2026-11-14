# G4′ PREREGISTRATION V1 — one-shot sealed test (EIT_EAG) — 2026-11-04
Author: Director. Written before Phase S training and before any access to `EvaluationData*`. Executed once, after Director review of Phase S.

## 1. Data
The 21 KTC2023 evaluation phantoms (3 per difficulty level 1–7, measurements as released for that level) with their reference data and
ground truths, read once by the G4′ script. No tuning, recalibration, threshold change or model choice after access.

## 2. Configurations (all fixed before access)
- Candidate: S-CA (3 seeds, best.pt each) + R1 with `r1_frozen_params_S.json` (a, b of S-CA) and V2 sim moments.
- Comparators: S-B + R1, S-T + R1 (3 seeds each), classical baseline P10 (Otsu2 three-level, as in S08/G4).
- Per seed predictions; the configuration score is the mean over its 3 seeds (no seed selection, no ensembling).

## 3. Endpoints
- **Primary:** mean official KTC score over the 21 phantoms. **Success: S-CA ≥ classical − 0.05.** Strong success: S-CA ≥ classical.
- Secondary: (a) paired per-phantom differences S-CA − classical and S-CA − S-B (mean, 95 % bootstrap CI over phantoms, 10 000 resamples,
  seed 0; Wilcoxon signed-rank, descriptive); (b) score per level; (c) arbitrary masks: the 3 level-1 phantoms (complete acquisitions)
  × 168 unique battery masks, S-CA vs S-B vs S-T (classical optional if run time allows), mean overall, seen/unseen families, per k;
  (d) the challenge-style sum of scores per level, reported for comparison with published KTC2023 results (cited, not recomputed).
- Failure of the primary endpoint is reported as such; no second sealed attempt.

## 4. Integrity
Inputs hashed before access; ground truths loaded only after all predictions are written and hashed; predictions and scores saved once.

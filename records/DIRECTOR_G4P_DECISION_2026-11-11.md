# DIRECTOR DECISION — G4′ sealed test — 2026-11-11
## Audit (read-only, on disk)
Prereg 4b3ac7ba…481d and Amendment 1 02ba3b74…c9a1 unchanged; amendment written 04:53 UTC, prereg/sealed-input locks 05:40 UTC (amendment
precedes access). Predictions levels 4adff859…65dc, masks 82dbe4c8…68e2 = values in the lock; console shows `G4P_PREDICTIONS_LOCKED` before
`G4P_GROUND_TRUTH_ACCESS_AUTHORIZED_AFTER_PREDICTION_LOCK`; one run folder only, no `--score-only` rerun. Report 35189246…0cf8,
provenance e1f66376…fd97. **Execution record ACCEPTED; all G4′ artefacts frozen; no second sealed attempt.**

## Result
- Primary: S-CA 0.5572 vs classical 0.4910 → threshold 0.4410: **PASS**; S-CA ≥ classical: **STRONG SUCCESS PASS** (+0.066).
- Paired S-CA − classical: 95 % bootstrap CI [−0.042, 0.165], Wilcoxon p 0.137 → **superiority over classical not established**.
  Paired S-CA − S-B: +0.066, CI [0.020, 0.129], p 6.7e-5 → contact-drift augmentation helps on independent data.
- By level: S-CA > classical at L2–L6 (largest L6 +0.73 sum); classical better at L1 (2.551 vs 2.287) and L7.
- Arbitrary masks, all 21 phantoms (full data verified): S-CA 0.554 > S-T 0.528 > S-B 0.517; S-CA highest at every k and on unseen D/P (+0.037 vs S-B).
- Scale-up: S-CA − pilot M1 +0.045 but S-B − pilot B0 −0.047. The dev "scale-up regression" did not replicate for S-CA; with augmentation,
  more sim data helped; without it, it hurt. Descriptive (pilot = 1 seed).

## Wording allowed in the manuscript
"met the preregistered non-inferiority margin and exceeded the classical mean; the paired difference was not statistically significant";
"contact-drift augmentation improved sealed-test performance over the identical recipe without augmentation (paired CI excludes zero)".
Not allowed: "outperforms classical reconstruction" without the CI; any claim for L1/L7.

## Next
Phase W authorized: results consolidation from frozen files only (no model run, no new sealed access), plus a descriptive real-data
mask-level analysis (H2 on sealed arbitrary masks, labelled exploratory). Then manuscript drafting.
Open choices for Tuan: (1) REAL01/02 16-electrode validation (1–2 weeks) or limitation; (2) permission to look up published KTC2023 scores (Rule 12).

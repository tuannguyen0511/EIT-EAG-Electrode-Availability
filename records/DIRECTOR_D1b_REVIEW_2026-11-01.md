# DIRECTOR REVIEW — D1b voltage rescale — 2026-11-01
Exploratory, inference only. Block C (G3 PASS, G4 FAIL, STOP-DEBUG), B0 and checkpoint selection are unchanged.

## 1. Verification
| Item | Result |
|---|---|
| `05_reports/D1b_VOLTAGE_RESCALE.md` ca77af47…3715 | match |
| `04_runs/EAG_D1b_rescale/provenance.json` 385f931e…7550 | match; model frozen, no training, no selection |
| `03_scripts/11d_d1b_voltage_rescale.py` | a1e2881b9b64e7301160da18abb503f65b232733cb19ba862d2011e46d1854d8 (recorded here) |
| R0 identity | 28/28 `array_equal` |
| Numbers in the executor report | re-read from `scores.csv`, `moments.csv`, `input_shift_after.csv`: agree |

## 2. What D1b shows (Director reading of the raw tables)
L1 scores (official KTC):
| Phantom | R0 | R1 LOO global | R2 LOO group | R3 LOO channel |
|---|---|---|---|---|
| P1 | 0.703 | 0.818 | 0.749 | 0.314 |
| P2 | 0.686 | 0.881 | 0.845 | 0.420 |
| P3 | 0.857 | 0.931 | 0.924 | 0.181 |
| P4 | 0.192 | 0.365 | 0.364 | 0.093 |
| mean | 0.609 | **0.749** | 0.720 | 0.252 |

1. **The gain is global, not P4-specific.** R1 has a ≈ 0 (−0.02 to 0.04) and b = 1.20–1.44 in all folds, i.e. it is a uniform shrinkage of the
   real input toward the sim mean by about 1/1.3. It improves all four phantoms (+0.07 to +0.20) and all levels (L1–L7: +0.05 to +0.14).
   → New hypothesis **H-amp** (global amplitude mismatch: real ΔU_norm is broader than the sim-train distribution). **Supported, 4/4 phantoms, LOO.**
   Plausible physical cause (not yet tested): the sim contrast range (resistive σ ≈ 0.06–0.09, conductive σ ≈ 5, background 0.745) is narrower
   than the KTC objects (plastic ≈ insulating, metal ≈ perfectly conducting). H-ref (reference rescale, D1 P-a) did not reproduce this gain,
   so the mismatch is in ΔU, not in Uref.
2. **The P4-specific anomaly is not removed.** After R1/R2, P4 on-current channels still have mean |z′| 2.02 (others 0.41) and 11 % outside
   sim [p1, p99]. R2 cannot fix it because its on-current scale is estimated from P1–P3, which do not have the anomaly. This is consistent
   with a contact change specific to the P4 acquisition (H-z). P4 L1 0.365 remains far below classical 0.669.
3. Per-channel arms (R3, R4) are harmful: 3–4 samples per channel cannot estimate 2356 moments.
4. R1 L1 mean 0.749 is above the G4 threshold 0.6965, but it is post hoc, on the same 4 phantoms that motivated it, and is **not a G4
   re-evaluation**. G4 FAIL for B0 stands.

## 3. Answers
1. Voltage-distribution mismatch contributes: **yes** — mainly a global amplitude mismatch (H-amp), plus a P4-specific on-current anomaly (H-z).
2. Remaining P4 error warrants investigation: **yes**, limited to the on-current pathway; it is one phantom, so it is tested with fixed arms, not tuned.
3. D2 authorized as an isolated phase under `06_prereg/D2_PREREG_V1.md` (written and hashed before any D2 code runs).

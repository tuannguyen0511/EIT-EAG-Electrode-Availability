# DIRECTOR DECISION — Phase S — 2026-11-11
Verified on disk: `05_reports/S_SCALEUP.md` ab9c2f3b…032b, provenance e9a78669…ea81, `r1_frozen_params_S.json` d669f2af…8a3c,
`sim_moments_V2.npz` f4461f2e…0886, prereg S 542f4525…47f7, G4′ prereg 4b3ac7ba…481d (unchanged). Interrupted first evaluation kept
(`04_runs/EAG_S_eval_interrupted_20261110_173004`).

## 1. Accepted
- Phase S execution complete: 9/9 runs, 9/9 G2, 9/9 G3(a′).
- **H2 CONFIRMED (preregistered):** H2a pass for all S-CA seeds; H2b OED_D ΔR² 0.147 (≥ 0.05), p_Holm 0.0003, LOFO gain +0.153 (M121 excluded).
- S-CA remains the G4′ candidate (3 seeds, no seed selection). R1 freeze (V2 moments, all 4 dev phantoms) approved.

## 2. Finding the executor report did not state: scale-up improved sim but not real
| Arm (dev arbitrary masks, R1) | pilot (6k, 150 ep) | Phase S (100k, 40 ep, 3-seed mean) |
|---|---|---|
| B0 / S-B | 0.616 | 0.592 |
| T1 / S-T | 0.622 | 0.577 |
| M1 / S-CA | 0.660 | 0.631 |
Sim val rose 0.70–0.71 → 0.76 for all arms. On P4 the pilot fix is largely lost (S-CA P4 L1 0.194 / 0.197 / 0.686 by seed;
arbitrary-mask P4 0.18–0.21 vs pilot 0.363); S-T no longer fixes P4 either. S-CA still beats S-B and S-T on every dev metric
(+0.039 / +0.053 arbitrary masks), mainly through P1 and P3. Interpretation (hypothesis, not tested): a better fit to the sim
distribution reduces tolerance to real-data shift. This is reported, not acted on: changing the candidate now would be selection on dev.

## 3. Decisions on the executor's list
D1 accept; D2 record S_H2_CONFIRMED = TRUE; D3 S-CA retained; D4 G4′ §2 already fixes the seed rule (per-seed predictions, configuration
score = mean over 3 seeds, no ensembling); D5 approved; D6 manuscript limitations: M0b amplitude −6.78 % (D-12), P4 seed sensitivity,
scale-up regression (§2), 4 dev phantoms; D7 G4′ authorized under `G4P_PREREG_V1.md` + amendment `G4P_AMENDMENT_1.md` (written before access).

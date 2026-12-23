# RUN_REGISTRY — EIT_EAG
| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |
|---|---|---|---|---|---|---|---|
| EAG_S00_env | S00 | 05_reports\S00_finalize.py@194a498a9584663d99bd2ca5b07fc88828eb9e011d43872864e9cb7f32d5c50a | N/A (environment audit) | N/A | 05_reports/;06_prereg/ | PASS | 2026-10-21 |
| EAG_S01_audit | S01 | 03_scripts/01_audit_ktc.py@05cfa66b5abe57648fba569a6fe15cbe96fab8117a13c45b81e920030a9b3abe | 04_runs/EAG_S01_audit/input_sha256.json | N/A | 04_runs/EAG_S01_audit/ | PASS | 2026-10-21 |
| EAG_REV_A_stats | post hoc; frozen tables; no sealed raw access | 44c712d0 | 44c712d0 | post hoc; frozen tables; no sealed raw access | 04_runs/EAG_REV_A_stats | post hoc; frozen tables; no sealed raw access | 2026-11-16 |
| EAG_REV_A_oed | post hoc; exact OED; 11 sensitivity settings | 860d9607 | 860d9607 | post hoc; exact OED; 11 sensitivity settings | 04_runs/EAG_REV_A_oed | post hoc; exact OED; 11 sensitivity settings | 2026-11-16 |
| EAG_REV_B_LC_s42 | REV1-B LC | 03_scripts/29_rev_train.py@eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693 | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV_B_LC_s42/ | PASS | 2026-11-16 |
| EAG_REV_B_PA_s42 | REV1-B PA | 03_scripts/29_rev_train.py@eb70a85bfe1cee47934587a7df9877cec0f53fc46f63a9f3fca1bd70e4cc5693 | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV_B_PA_s42/ | PASS | 2026-11-17 |
| EAG_REV2_C_GA_s42 | REV2-C GA | 03_scripts/33_rev2_gain_train.py@ab4ada98dfd65abb1d6778840cb6c90cbb6a3b58f8e199eb715827fd5e895f8b | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV2_C_GA_s42/ | PASS | 2026-11-19 |
| EAG_REV2_C_GACA_s42 | REV2-C GACA | 03_scripts/33_rev2_gain_train.py@ab4ada98dfd65abb1d6778840cb6c90cbb6a3b58f8e199eb715827fd5e895f8b | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV2_C_GACA_s42/ | PASS | 2026-11-19 |
| EAG_REV2_C_eval | REV2-C GA/GACA evaluation | 03_scripts/33_rev2_gain_train.py@ab4ada98dfd65abb1d6778840cb6c90cbb6a3b58f8e199eb715827fd5e895f8b | 04_runs/EAG_REV2_C_eval/provenance.json | 42 | 04_runs/EAG_REV2_C_eval/ | PASS | 2026-11-20 |
| EAG_REV3_B_NM_s42 | REV3-B NM | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV3_B_NM_s42/ | PASS | 2026-12-06 |
| EAG_REV3_B_GA_s44 | REV3-B GA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_GA_s44/ | PASS | 2026-12-06 |
| EAG_REV3_B_AMP_s42 | REV3-B AMP | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 42 | 04_runs/EAG_REV3_B_AMP_s42/ | PASS | 2026-12-06 |
| EAG_REV3_B_NM_s43 | REV3-B NM | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_NM_s43/ | PASS | 2026-12-06 |
| EAG_REV3_B_GA_s43 | REV3-B GA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_GA_s43/ | PASS | 2026-12-06 |
| EAG_REV3_B_AMP_s44 | REV3-B AMP | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_AMP_s44/ | PASS | 2026-12-07 |
| EAG_REV3_B_GACA_s43 | REV3-B GACA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_GACA_s43/ | PASS | 2026-12-07 |
| EAG_REV3_B_LC_s43 | REV3-B LC | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_LC_s43/ | PASS | 2026-12-07 |
| EAG_REV3_B_NM_s44 | REV3-B NM | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_NM_s44/ | PASS | 2026-12-07 |
| EAG_REV3_B_GACA_s44 | REV3-B GACA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_GACA_s44/ | PASS | 2026-12-07 |
| EAG_REV3_B_PA_s43 | REV3-B PA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_PA_s43/ | PASS | 2026-12-07 |
| EAG_REV3_B_AMP_s43 | REV3-B AMP | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 43 | 04_runs/EAG_REV3_B_AMP_s43/ | PASS | 2026-12-07 |
| EAG_REV3_B_PA_s44 | REV3-B PA | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_PA_s44/ | PASS | 2026-12-07 |
| EAG_REV3_B_LC_s44 | REV3-B LC | 03_scripts/38_rev3_train.py@3f1fdb1b73cafd8d5d6ddc1610e06f4714a83a23762a1bffe91608c0f9e91bbd | 02_data_sim/SIM_KTC32_V2_cache/cache_manifest.json@68a0fc42ac870d8ce818311e6624d3139b5ddaac41bad086a789577ef38cde9b | 44 | 04_runs/EAG_REV3_B_LC_s44/ | PASS | 2026-12-07 |

| EAG_S02_masks | S02 | 03_scripts/02_masks.py@967a9238d2028ec3e902f7ef81689d4f8542520f0104d1ebeb4cc924290b7d4c | 01_data_real/REAL03_KTC2023/Codes_Python/Codes_Python/TrainingData/ref.mat@105ad8efb5ebc00729b88e682760e5bf29ebb9d6b7db56cf695d9c1fb0b3e6c8 | N/A | 04_runs/EAG_S02_masks/ | BLOCKED | 2026-10-21 |

| EAG_S02_masks_A1 | S02 Amendment A-1 | 03_scripts/02b_masks_amendment_A1.py@814460201caa43f57d548f4e55cdd80c31095a38f89e6274560b261cc0d6a535 | 04_runs/EAG_S02_masks_A1/input_sha256.json | N/A | 04_runs/EAG_S02_masks_A1/ | PASS | 2026-10-21 |

| EAG_S03a_formal_revalidation | S03a | 03_scripts/03e_parity_gt_final.py@5050c93fbd72fc02ad7c2b9971fd69b2a6ac05bf514d1d203cd53837cd201b3a | 50 pilot samples | 04_runs/EAG_S03a_formal_revalidation | PASS | 2026-10-21 |

<!-- EIT_EAG_BLOCK_A_S03B_CLOSEOUT_20261021 -->

## Block A closeout — S03b (2026-10-21)

Status: **A0–A4 TECHNICAL PASS; DIRECTOR REVIEW PENDING**.

- Run: `04_runs/EAG_S03b_finalization/`
- Samples: 6000; seeds 1001–7000
- Dataset: `02_data_sim/SIM_KTC32_V1/`
- Report: `05_reports/S03b_full_validation.md`
- Final report: `05_reports/BLOCK_A_report.md`
- Manifest SHA256: `47ba80d00d7caa3c8eb5f7800d02d02812fc27d0bae218b732e1fb5c75ed6b8b`
- Split SHA256: `aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f`
- MATLAB wall time: 4606.819 s
- Next action: Director review; Block B not authorized.


## EAG_B0_preflight — 2026-10-21T21:46:18
- Status: FROZEN_PASS_SMOKE_PENDING
- Frozen evidence: `04_runs/EAG_B0_preflight/frozen_check.csv`
- Manifest verified: 6005/6005; missing=0; mismatches=0.
- Vendor files: 44; tree SHA256 `88adb90f5536ae5c88172d2921005a889372ca20554374e03e80a63136fe472e`.
- **D-2:** A3 parity PASS came from validator `03e_parity_gt_final.py`, written after the original checker `03b_parity_check.py` failed; threshold < 1e-6 unchanged; original failure retained.
- The ≥98% GT and ≤2 pp class-spread criteria come from the V1.2 execution plan, not `PILOT_GATES_V1.md`.
- Block B scope follows V1.2: S04, S05, S06, S08; G3 and G4 remain in Block C.


## Amendment A-2 — EAG_A2_SIM_V2_GEN
- Director approval: 2026-10-21 22:05.
- Status: STARTED; V2 only, no training/evaluation.
- C-a: `04_runs/EAG_A2_SIM_V2_GEN/function_identity.csv`.
- Original generator remains read-only.

- A2 recovery: initial C-b failed due to invalid MATLAB `04a_*` script filenames. Original logs preserved. New valid-name runner/wrapper aliases created; 5/5 physics functions byte-identical. No frozen source changed.

- A-2 SIM_KTC32_V2: generation and full validation COMPLETE, 100000 MAT files, manifest SHA256 `5844570285c7ecd8a0cea7a1d5ca0270a58dda55396912688aa07c40d853f6d0`. See `05_reports/A2_SIM_V2_full_validation_resume.md`.


## D-4 — Director/PI seed-scope decision

"D-4 (2026-10-23, PI decision): P8/P9 preregister seeds 42, 43, 44. At this stage only seed 42 is trained and evaluated.
Seeds 43 and 44 are PENDING, not cancelled. Consequences fixed in advance:
(i) G2 is evaluated on seed 42 only and reported as 'single-seed (1 of 3 preregistered)';
(ii) G3(a) needs the seed spread and is NOT EVALUABLE with one seed;
(iii) G3 = G3(a) AND G3(b), so G3 cannot PASS and the pilot cannot reach GO until seeds 43/44 are trained and evaluated;
(iv) any G3(b) computed on seed 42 alone is labelled INTERIM and is not a gate result."

D-4 update (PI, 2026-10-24): seeds 43/44 CANCELLED for the pilot.
D-5 = 06_prereg/PILOT_GATES_AMENDMENT_D5.md (single-seed G3(a′) replaces G3(a); written before any G3 computation); SHA256 75b5482789264c40cd1b20745dd6f7e07d1c2aa902819e26106bfa66672190ae.

## Block B closure (Director, 2026-10-30)
| RUN_NAME | stage | evidence | status |
|---|---|---|---|
| EAG_S04_oed | S04 OED | 04_runs/EAG_S04_oed/status.json@7688e26a2bb9aca2f9bf397b2af54f3bd8b1c6a5dd7d8eba0d3d58d82c594c22; oed_battery_v1.parquet@856c441113ee835b7f1f192a2ef8acd89dacbf07d30df33eb01fcf91a73719e2 | S04_HARD_PASS |
| EAG_S05_B0_seed42 | S05 train | 04_runs/EAG_S05_B0_seed42/status.json@a073c5315a40bcafca3841a83aa7420bf332f941ba7dd6bf778e45ee8eacc3db; best.pt@e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1 | S05_HARD_PASS |
| EAG_S06_eval_seed42 | S06 eval + G2 | 04_runs/EAG_S06_eval_seed42/provenance.json@cadc8a951df2c1f7b590fd4a98abcd957deb72ad84a0e6c04fcbab27cae7d342 | PASS; G2 single-seed PASS |
| EAG_S08_classical | S08 P10 | 04_runs/EAG_S08_classical/summary.json@b6f159d27230b247be8ce1826b74bd4492373b7041b5868c850596558fb772ef | S08_COMPLETE_NO_SCORE_GATE |
- D-6 (approved 2026-10-30): M121 zero-valid fallback, all-background for exactly-zero images, 200 rows. Evidence 04_runs/EAG_S08_classical/zero_valid_execution_20261030T124533764846Z.json.
- D-7 (approved 2026-10-30): FFT scorer for S08 shards M029–M196; M001–M028 official scorer; equivalence max |Δ| 2.78e-16 (fast_scorer_audit.json@9e94ad58f52c3353f7df9e410cdaa3cf32c66cae33d52de8bc6a2641b80343be).
- D-8: runtime KTCcircmesh __spec__ guard, 1 repair, no source modified, no numerical effect.
- D-9 (Director, before any G3 computation): 06_prereg/PILOT_GATES_AMENDMENT_D9.md@26bd9a9dca8f7cbd9e11bff63c6829a71227f3efed2adf7a2efa8687dfafb21d — log(OED_A) in G3(b); sensitivity S-a (without M121), S-b (raw OED_A) exploratory.
- Block B status: CONDITIONAL APPROVE → conditions met by 05_reports/BLOCK_B_closure_addendum.md. Block B APPROVED.

<!-- BLOCK_C_R2_REGISTRY_2026-10-31 -->
## Block C confirmatory finalization (2026-10-31)

Recovery-aware registry entries. Previous entries remain unchanged.

- **EAG_S07_G3** | execution: COMPLETE | gate: PASS | evidence: `04_runs/EAG_S07_G3/g3_result.json` | evidence SHA256: `d6600985595d5541465855a657803c55989e54625e2cb9cf9190dfe67b7fff73` | provenance: `04_runs/EAG_S07_G3/provenance.json` | provenance SHA256: `4d53bad423dbec2e77b6d899bfebb859fdba67a297aa2b43dcb992f4cd658626`
- **EAG_S09_G4** | execution: HARD_STOP | gate: NOT ESTABLISHED | evidence: `04_runs/EAG_S09_G4/provenance.json` | evidence SHA256: `8c374ff5626a5e578bcd84dbad9296ed94b163e2686e5f28ef482d323756ccf7` | provenance: `04_runs/EAG_S09_G4/provenance.json` | provenance SHA256: `8c374ff5626a5e578bcd84dbad9296ed94b163e2686e5f28ef482d323756ccf7`
- **EAG_S09_G4_R1** | execution: HARD_STOP | gate: NOT ESTABLISHED | evidence: `04_runs/EAG_S09_G4_R1/provenance.json` | evidence SHA256: `d20eeaf3b129b829633b48637a47798f6051e51dae931c68e1a793bf4f5903ce` | provenance: `04_runs/EAG_S09_G4_R1/provenance.json` | provenance SHA256: `d20eeaf3b129b829633b48637a47798f6051e51dae931c68e1a793bf4f5903ce`
- **EAG_S09_G4_R2** | execution: COMPLETE | gate: FAIL | evidence: `04_runs/EAG_S09_G4_R2/g4_result.json` | evidence SHA256: `bf7144a1916950c980a9a2f49afab53941291e961baba2269ab8e6ea84175df6` | provenance: `04_runs/EAG_S09_G4_R2/provenance.json` | provenance SHA256: `5ac7a2083cb98ee5c38f261e07ba6fb2cfe58f295295105985cbde000fcf6ce7`

Block C suggested decision: **STOP-DEBUG**.
Director retains final decision authority.

- D-10 (Director, 2026-10-31): Block C decision STOP-DEBUG (time-boxed). Clarifies the uncovered case "G3 pass + G4 fail" = STOP-DEBUG of the sim-to-real path only; authorizes D1 diagnostic (no training). Source 00_docs/plan/DIRECTOR_BLOCK_C_DECISION_2026-10-31.md@b2a320702dfbdeff23f7ebb8e7c06cf83d6f5d52b1c1481d90ffce6642bba45d

- D1 review (Director, 2026-10-31): D1 R2 accepted (EAG_D1_diag_R2; D1/R1 HARD_STOPs = input parsing only). H-z supported (observational, P4 on-current channels mean|z| 2.83 vs 0.58); H-ref weak; H-noise not supported; H-shape inconclusive. D2 needed, not yet authorized (preregistration first). D1b inference-only rescale probe authorized. Block C results unchanged. Source 00_docs/plan/DIRECTOR_D1_AUDIT_2026-10-31.md@a1f61d76efe0b4bf981cc3e87f6cca9a689270271bb67f7afb2ba76a2636f2de

- D1b review (Director, 2026-11-01): EAG_D1b_rescale accepted (report ca77af47…3715, provenance 385f931e…7550, script a1e2881b…54d8). H-amp (global amplitude mismatch) supported 4/4 LOO; P4 on-current anomaly persists (H-z). Not a G4 re-evaluation; G4 FAIL stands. Source 00_docs/plan/DIRECTOR_D1b_REVIEW_2026-11-01.md@3b698f603ed30e6da266ff6c762630285b9bcec407462f2d1180233110b98986
- D-11 D2 preregistration (Director, 2026-11-01, before any D2 code): arms T1 (no on-current channels), T2 (global gain aug), T3; test-time R0/R1; fixed eligibility + dev rule; sealed test not authorized. Source 06_prereg/D2_PREREG_V1.md@31e4fdf0821749c0ae45b7e6ce01ca4bf7eb832c3c408fbd4f88fb7fd7bb8c58

- Master plan V3 (Director + Tuan, 2026-11-01): R1 voltage-scale calibration = standard pre-processing for all real evaluations (no novelty claim); novelty package C1-C3; phases D2 -> M -> S (V2 100k) -> H -> R -> W. A1 mechanism analysis (CPU, exploratory) authorized in parallel with D2. Source 00_docs/plan/EIT_EAG_MASTER_PLAN_V3_2026-11-01.md@e62bd3bb0164ec20a2dbcc028e8441ba697fbdfae9563404e7867ecdeb274040

- A1 review (Director, 2026-11-01): EAG_A1_mechanism accepted (report bf756011...5e0f). Mask-level: OED_D explains B0 beyond k+N_valid without M121 (dR2 0.108, LOFO 0.120, p_Holm 0.001); classical limited by coverage (max_gap, OED_A); protocol symmetry = identity. Contact: on-current support confirmed, amplitude from FEM; P4 common-mode offset R2 0.97. M0 contact library (CPU) authorized. Source 00_docs/plan/DIRECTOR_A1_REVIEW_2026-11-01.md@ca010336b60c74d55e4406ca80026e5a1a7e87971f831fd3514bf16e418d5696

- M0 review (Director, 2026-11-01): EAG_M0_contact accepted (initial HARD_STOP + verified recovery 14b). Additivity PASS; P4 offset R2 above sim null. Amplitude spec inconsistency (Director error) -> Option B physical library U(z0+s*dz)-U(z0), s fixed from M0; M0b authorized (CPU). Source 00_docs/plan/DIRECTOR_M0_REVIEW_2026-11-01.md@67f9a2cce2e42379753daa73ff335d866be58c411b17b0b8bf1969f6d5b1de79

- D-12 (Director, 2026-11-01): M0b amplitude gate FAIL (p95 0.07835 vs target 0.08405, -6.78%, tolerance 5%) accepted as documented exception; no re-scaling. Reason: target (1.5 x max real dev offset) is a design choice, observed p95 = 1.40 x max real offset still covers all dev phantoms; re-calibrating on dev would be retrospective tuning. library_phys.npz@7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87 approved as the only contact-drift library for Phase M. M0b report@5b9ddde5...181b, provenance@7dead966...b513.

- D2 training accepted (Director, 2026-11-03): T1 best.pt b856cf50...c5fd (val 0.70239), T2 3c39ed59...5c (0.67256), T3 b81fb03c...925c (0.66504); frozen. Next: 12b_d2_evaluate.py (b5e8efc5...2b25) as preregistered. D-13: prereg wording "same 200 test IDs" wrong (S06 used 600); B0 gates stay frozen (600), matched B0-200 computed descriptively by Director. Sealed test not authorized. Source 00_docs/plan/DIRECTOR_D2_TRAINING_DECISION_2026-11-03.md@de1ab0df3c03d0589b1cfaeb11e8e0a5f7104e8c32632635a6e8098449c14ced

- 12b preflight HARD_STOP (2026-11-03): EXPECTED SHA for 03_scripts/11d_d1b_voltage_rescale.py in 12b was wrong (4533...1cbe); true file a1e2881b...54d8, equal to D1b provenance script_sha256, file unchanged since 2026-10-31. No output written. Fix = correct the constant only (12b R1). Rule 13 added (crash fixes go directly to chatbot).

- D2 OUTCOME A accepted (Director, 2026-11-03): candidate B0+R1 per prereg (T1 R1 within 0.01 tie). STOP-DEBUG lifted for sim-to-real path (dev evidence). R1 frozen params r1_frozen_params.json@8bfe8e54...78b4. Gain augmentation dropped. Sealed test NOT authorized (reserved for final Phase S recipe, G4prime). D-13 matched B0-200 computed; D-14 evaluator R1/R2 edits (SHA const; D2a strata) accepted. Source 00_docs/plan/DIRECTOR_D2_DECISION_2026-11-03.md@43959ea86a6ad6adf64d90bc494e7885c44ad72b15c6b1e387dfecfcfe584cf5
- D-15 Phase M preregistration (before any M code): arms M1 contact-drift aug, M2 injection-loss curriculum, M3 both; selection by dev arbitrary-mask mean. Source 06_prereg/M_PREREG_V1.md@5920e891c02ada73ad2536df3190cf53fa8b3292e2812edd9c2bf7dedbcca950

- Phase M accepted (Director, 2026-11-04): RECIPE_FIXED = M1 (contact-drift augmentation); M1 best.pt a838649e...5319. Source 00_docs/plan/DIRECTOR_M_DECISION_2026-11-04.md@1b0e45050f41a1b82931a9bee7ba53772ab23dff639b6866e3c4df2c90a95ca8
- D-16 Phase S prereg + amendment authorising SIM_KTC32_V2 (100k train; V1 val/test unchanged; arms S-B, S-T, S-CA x seeds 42/43/44; 40 epochs; H2 confirmatory). Source 06_prereg/S_PREREG_V1.md@542f45256f25ba71cbd04e0cc8c014d1bbb35bc17d6f9bca38dfe993969c47f7
- D-17 G4prime sealed-test prereg (written before Phase S training and before any EvaluationData access; not executed). Source 06_prereg/G4P_PREREG_V1.md@4b3ac7ba778a5e1e641bb0f905117dadf43c56e03852c649f2a5807edc7c481d

- Phase S accepted (Director, 2026-11-11): 9/9 runs, G2/G3a 9/9; H2 CONFIRMED (OED_D dR2 0.147, p_Holm 0.0003). Scale-up regression on real dev noted (S-CA 0.631 vs pilot M1 0.660; P4 fix largely lost), not acted on. S-CA retained as G4prime candidate. Source 00_docs/plan/DIRECTOR_S_DECISION_2026-11-11.md@a7e69d6acc35f99350a1c9385abeba0049165e8c60a737cdad80647abe5afce2
- D-18 G4prime Amendment 1 (before sealed access): adds pilot B0/M1 as secondary, EvaluationData_full for arbitrary masks if verified, classical masks on L1 only. G4prime AUTHORIZED. Source 06_prereg/G4P_AMENDMENT_1.md@02ba3b7429081b5d2bf1cbc465a3feaf190fdb49d655f58e458b3dbdd6e7c9a1

- G4prime ACCEPTED (Director, 2026-11-11): primary PASS (S-CA 0.5572 vs classical 0.4910, threshold 0.4410), strong success PASS; paired S-CA-classical CI [-0.042, 0.165] (not significant); S-CA-S-B +0.066 CI [0.020, 0.129]. One run, GT after prediction lock verified. All G4prime artefacts frozen; no second sealed attempt. Phase W (W0 consolidation, frozen files only) authorized. Source 00_docs/plan/DIRECTOR_G4P_DECISION_2026-11-11.md@cd0493553b791a1f919c0e4d98e2cb207bba217c3d01bcd4c0f9a5709601a3b4

- KTC2023 leaderboard comparison compiled (Director, 2026-11-11; web lookup authorised by Tuan): S-CA sum21 11.70 vs team-best 06 16.03, 02 13.04, 01 12.97, 04 11.77, 07 10.68, 05 9.31, 03 6.05. File 07_paper/KTC2023_LEADERBOARD_COMPARISON.md.
- D-19 Phase X (16-electrode generality, REAL01 cases 01-22 + REAL02 79) plan V1; X1 prep authorised (no training). Predictions P-X1..P-X3 stated before any 16-el result. Source 06_prereg/X_PLAN_16EL_V1.md@09a75313aa352605799dfde0d5439b36c138ff377ae09213973bc251251db0e6

- X1 accepted (Director, 2026-11-12): report 64ff6d17...e8fd, provenance 6d6715a6...44e8; 52k 16-el sims, 203 unique masks, OED, contact library, registration identity (margins 0.49/0.37). Decisions D1 (seen = any C/R alias; 19 overlap masks counted seen), D2 (registration accepted, disclosed), D3 (REAL01 per-case vh as reference) in X2 prereg.
- D-20 X2 preregistration (before any 16-el training): B16, CA16 x seeds 42-44; P-X1 orbit test, P-X2 CA no-benefit test, P-X3 OED_D test; REAL01 01-22 + REAL02 79 test-only. Source 06_prereg/X2_PREREG_V1.md@8bd25afa4fd13f443f51d41afd945fa3712b78d23214795ddc9ac14ebbe96ea5

- D-21 X2 deviation: only seed 42 run (seeds 43/44 dropped after seeing B16 s42 val) -> X2 exploratory. X2 s42 accepted as integrity-verified exploratory (report 4b26825d...0444): G2 pass; P-X1 not supported (0.0116 > 0.01); P-X3 not supported (dR2 0.0145); P-X2 no benefit; networks << classical on REAL01/02. Suspected label-frame mismatch (renderGT vs calc_slices) and input-scale issue -> read-only diagnostic X2D authorised; fixes only if shown without real labels. Source 00_docs/plan/DIRECTOR_X2_DECISION_2026-11-13.md@d1aeae76f69a1ba1ba9f95e2e132dc4f694eb73e88688b8ea156da56cc19b569

- D-22 calibration check (Director, 2026-11-13, at Tuan request): all real-data evaluations used a calibration step, but the global (scalar a,b) variant R1, not Tuan per-channel rescale-to-sim-moments method (spec 2026-09-11). KTC: per-channel infeasible with 4 dev phantoms (D1b R3/R4 harmful); sealed G4prime closed, unchanged. X2 16-el: per-channel feasible (22/79 cases) -> added as X2D Stage 5 (leave-one-case-out per channel, clip 8, ddof 0), labelled post hoc exploratory.

- D-23 X2D-T6 accepted (Director, 2026-11-13): h5py transpose of MATLAB v7.3 labels proven on sim only (T6 200/200); prediction.T applied post-inference; corrected s42 real: REAL01 networks > classical (+0.058 masks), REAL02 < classical (-0.037), pooled CI includes 0; P-X2 no benefit. Stage 5 per-channel calibration was not run. X2 Amendment 1: train seeds 43/44 unchanged, final 3-seed evaluation with T6, R1 primary + per-channel secondary. Source 06_prereg/X2_AMENDMENT_1.md@2031ea2f6fa07a28aec35aee5da82dc4cf9518fc5512319d4eb5c6499098badb

- X2 Amendment 1 revised (Tuan decision 2026-11-13): seed 42 only (no seeds 43/44; Rule 14); final X2 evaluation = T6 + per-channel calibration (Rule 15), R1-global+T6 kept as reference. Source 06_prereg/X2_AMENDMENT_1.md@d78e35016f61310d1205f303b4ad853fb0aaa69274af06605a11e290cc5596d1

- X2-R2 closed (Director, 2026-11-13): per-channel LOO calibration + T6 lowered Dice vs R1-global + T6 on REAL01 and REAL02; reported 16-el result = R1-global + T6 (preregistered primary). P-X2 flag erratum (CA16-classical rows = N/A). No further selection on the 101 cases. Rule 15 revision pending Tuan. Source 00_docs/plan/DIRECTOR_X2R2_DECISION_2026-11-13.md@9f2df5c4fb1615fcfe3d2633520937ebaa6d0642cb0c41bf87cfeb013615b1fb

- Rule 15 revised (Tuan, 2026-11-13): EIT_EAG calibration = R1 global; per-channel tested and lower, one supplementary sentence.

- W0 accepted with fixes (Director, 2026-11-13): tables T1-T5, figures F1-F5 (W0_TABLES.md 1c34989a...0f17, provenance 4159addc...e58e). Findings: Phase S G3a k6 range ~0.01 fails at k6 for all seeds (G3a passes via k8,k10); sealed L1 matched masks classical 0.789 > S-CA 0.687 driven by sealed L1 phantom 3 (0.27 vs 0.665); real-mask H2 OED_D dR2 0.049 (exploratory); sim-real mask rho 0.92. 16-el part missing -> W0b authorised (F3/F4/F5 fixes, T1b, T4b, T6, S-X, F6).

- W0b accepted (Director, 2026-11-13): W0b_TABLES.md 18db7001...6488, provenance 3f6e6d6a...c9d9; T1b, T4b, T6a-e, S-X, F1/F3/F4/F5/F6 checked. Minor items for final figure pass: F3 N_valid=0 annotation arrow crosses data cloud; F1 empty band above legend. Writing phase W1 can start.

- W1 manuscript draft v1 (Director, 2026-11-13): IEEEtran for IEEE TIM, 07_paper/W1/main.tex@7a481f2d06b2f01a71b3a7ec638ef3c8229f57077b914a4e12758bdbee24fb06 + refs.bib (entries marked VERIFY) + README_W1.md (open TODOs). Style checks: no we/our/us, no listed AI-style words.

- GitHub release accepted (Director, 2026-11-14): https://github.com/tuannguyen0511/EIT-EAG-Electrode-Availability, tag v1.0.0, commit c90be52, 15 release assets, 206 files hashed. Privacy scan: e-mail matches are only the scan patterns inside scripts/25_github_pack.py (no address published); Windows paths are local project/EIDORS paths in scripts (no personal data). requirements.txt unpinned -> pin with pip freeze in v1.0.1. Manuscript Code Availability updated to release v1.0.0.
| EAG_REV_C_classical | REV1-C (E2/E11) | 03_scripts/28_rev_classical_masks.py@0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2 | SEALED_SHA256_MANIFEST@7f7daa90938b5bfaa0c2f012c3fb92e93b000d3f7b7b903159e840ca7aaa907b | 42 | 04_runs/EAG_REV_C_classical/ | PASS | 2026-11-17 |
| EAG_REV_C2_parity | REV1-C2 parity audit | 03_scripts/28b_rev_classical_parity.py@8e1f7785c47dd14db674bc2c8dea8099b867bd6c9bb54585c770bc4cf45a1bbd | SEALED_SHA256_MANIFEST@7f7daa90938b5bfaa0c2f012c3fb92e93b000d3f7b7b903159e840ca7aaa907b | 42 | 04_runs/EAG_REV_C2_parity/ | PASS | 2026-11-17 |
| EAG_REV_D_eval | REV1-D (E3/E4/E7/E8 HF2) | 03_scripts/30d_rev_d_hf4.py@20817a228e3fcd0c578125b64d05dde1796191520a653ab250df173086fddb07 | SEALED_SHA256_MANIFEST@7f7daa90938b5bfaa0c2f012c3fb92e93b000d3f7b7b903159e840ca7aaa907b | 42 | 04_runs/EAG_REV_D_eval/ | PASS | 2026-11-18 |
| EAG_REV_D2_detector | REV1-D2 (simulation contact detector) | 03_scripts/30d_rev_d2_hybrid.py@682d68cd218cab75bc518b15c0f9fb3860802d32dde8f3561469ee01d627cffd | 02_data_sim/SIM_KTC32_V1/test_ids_200; V2:1..500 | 42 | 04_runs/EAG_REV_D2_detector/ | PASS | 2026-11-18 |
| EAG_REV2_A_gain | REV2-A post hoc gain analysis | 03_scripts/31c_rev2_gain_analysis_hf3.py@ccbc867bbddd3ae431563cd831ced4c175aa2611fc2c617b4ed7a3020c21398c | KTC2023 manifest | 42 | 04_runs/EAG_REV2_A_gain/ | PASS | 2026-11-18 |
| EAG_REV2_B_gainnorm | REV2-B post hoc gain normalization | 03_scripts/32_rev2_gain_norm.py@82c04a92a294b576da8f48093804025c978d01e452896f49d927cc869ac54c6a | KTC2023 manifest | 42,43,44 | 04_runs/EAG_REV2_B_gainnorm/ | PASS | 2026-11-18 |
| EAG_REV2_D_stats | REV2-D post hoc | 03_scripts/34b_rev2_stats_hf2.py@9122a67ca4c6341b1b7205343b0eb44c5d52705e9bda0c37d908f87d027a45a5 | SEALED_SHA256_MANIFEST@7f7daa90938b5bfaa0c2f012c3fb92e93b000d3f7b7b903159e840ca7aaa907b | 42 | 04_runs/EAG_REV2_D_stats/ | PARTIAL | 2026-11-19 |

D-REV3: Tuan 2026-12-02 requests seeds 43 and 44 for the post hoc models (GA, GACA, LC, PA) and seeds 42-44 for the new arms NM and AMP; overrides Rule 14 for REV3 only.
| EAG_REV3_E_real01_audit | REV3-E | 03_scripts/41_rev3_real01_audit.py@1c608ee260d6d08fcb71fdf187880075f6f02472c36043b1fbf2ff2fa7afc98f | 04_runs/EAG_X1/provenance.json@6d6715a607fa8d264f8216dcf9d408184c7c5258c6e05dce8141801ebbe844e8 | N/A (audit) | 04_runs/EAG_REV3_E_real01_audit/ | PASS | 2026-12-06 |
| EAG_REV3_A1_chain | REV3-A | 03_scripts/36_rev3_chain_gain.py@e54b672e245686356aa1fa36cbeb8e35b3c21de00a42e2f7c0d25a84e1cc92d5 | provenance.json | N/A | 04_runs/EAG_REV3_A1_chain/ | PASS | 2026-12-06 |
| EAG_REV3_A2_gain | REV3-A | 03_scripts/36_rev3_chain_gain.py@e54b672e245686356aa1fa36cbeb8e35b3c21de00a42e2f7c0d25a84e1cc92d5 | provenance.json | N/A | 04_runs/EAG_REV3_A2_gain/ | PASS | 2026-12-06 |
| EAG_REV3_A3_metric | REV3-A | 03_scripts/37_rev3_metric_protocol.py@6e22319e1dc5fcddc1ea8d69a6b87858e922ecaac6e614ce074f0eedac49271a | provenance.json | N/A | 04_runs/EAG_REV3_A3_metric/ | PASS | 2026-12-06 |
| EAG_REV3_A3_protocol | REV3-A | 03_scripts/37_rev3_metric_protocol.py@6e22319e1dc5fcddc1ea8d69a6b87858e922ecaac6e614ce074f0eedac49271a | provenance.json | N/A | 04_runs/EAG_REV3_A3_protocol/ | PASS | 2026-12-06 |
| EAG_REV3_R_check | D-REV3-R (post hoc) | 03_scripts/42_rev3_reviewer_check.py@9a266764807ae708872bcd4f69ad54c941d34972ef3343e561de49f49a182099 | SEALED_SHA256_MANIFEST@7f7daa90938b5bfaa0c2f012c3fb92e93b000d3f7b7b903159e840ca7aaa907b | 2026 (bootstrap) | 04_runs/EAG_REV3_R_check/ | COMPLETE | 2026-12-06 |
| EAG_REV3_A3_oed_audit | REV3-A3b | 03_scripts/43b_rev3_oed_audit.py@c34ed97f9d78556e48fdb22b4e1dcaf818b5103280ea1ab709808d5c549d7276 | provenance.json | N/A | 04_runs/EAG_REV3_A3_oed_audit/ | PASS | 2026-12-06 |
| EAG_REV3_A3_protocol_matched | REV3-A3c | 03_scripts/44_rev3_protocol_matched.py@3e3747fef7dc68636d12db3b66a55a2d7aa357ef5b48e236e129782bf1a04eda | provenance.json | N/A | 04_runs/EAG_REV3_A3_protocol_matched/ | PASS | 2026-12-06 |
| EAG_REV3_D_stats | REV3-D | 03_scripts/40_rev3_stats.py@f34c56fe59a6712d58e6a53b42b15ad1aedf74fa30374c94fb861f96d45fd563 | provenance.json | 42 | 04_runs/EAG_REV3_D_stats/ | PARTIAL | 2026-12-06 |
| EAG_REV3_C_eval | REV3-C post hoc evaluation | 03_scripts/39a_rev3_evaluate.py@78676111e3425316a27109e81c71aec6d18ceed8ef4626c39754f816dd40cf84 | aa55c4846e765125a8fb0d1f2f09f099317b8da931fe3e31014ebdde4f44872f | 42,43,44 | 04_runs/EAG_REV3_C_eval/ | PARTIAL | 2026-12-12 |
| EAG_REV3_D_uncertainty_HF2 | REV3-D | 03_scripts/40b_rev3_uncertainty_hf2.py@9fe5df5617b62948f91838bf833ae309af64ccb5a08210c3fb0f3b4436297f26 | provenance.json | 42 | 04_runs/EAG_REV3_D_uncertainty_HF2/ | COMPLETE | 2026-12-13 |
| EAG_REV3_D_supplement | REV3-D supplement (CSV only) | 03_scripts/45b_rev3_d_supplement_hf2.py@10841f4081b1802c7ee7ff26bf72398c65da982afebd41e6c7697802241add6c | provenance.json | N/A (no new RNG) | 04_runs/EAG_REV3_D_supplement/ | COMPLETE | 2026-12-13 |
| EAG_REV3_D_gain_debias_N1 | REV3-D gain debias N1 | 03_scripts/46_rev3_gain_debias_n1.py@1c064098d60e834c19626f0c37eddf94b54e03ecd49ef628f638aa33656fb489 | provenance.json | 42,43,44 | 04_runs/EAG_REV3_D_gain_debias_N1/ | COMPLETE | 2026-12-13 |
| EAG_W9_figures | W9 figures (CSV/NPZ only, post hoc) | 03_scripts/48_w9_figures.py@5a5fe345aa5680936463a9c13bb6832f5a79e4b8455c5d2e5ce246f2c656b8c2 | provenance.json | 42 (bootstrap) | 04_runs/EAG_W9_figures/ | COMPLETE | 2026-12-14 |
| EAG_W9_association_ci | W9 association intervals (CSV only, post hoc) | 03_scripts/49_w9_association_ci.py@3bec1b8ed1f8661433487f8f136bc866b2c4cf337a0b3f511aa02e2868b6506e | provenance.json | 42 (bootstrap) | 04_runs/EAG_W9_association_ci/ | COMPLETE | 2026-12-14 |
| EAG_W9_own_tank | Own 16-electrode tank, emulated electrode loss (56 sheets, classical MAP) | 03_scripts/52_w9_own_tank.py@0a0711682d452ef4a96f982417820326a9cb4a1c42c5dd14b0b1c4ae48969916 | settings.json | 20261214 (bootstrap) | 04_runs/EAG_W9_own_tank/ | COMPLETE | 2026-12-14 |
| EAG_W9_open16_final | Open UEF/KIT4 16-electrode tank (REAL01 01-22), emulated electrode loss, classical MAP; REAL02 excluded; first run kept in EAG_W9_open16 | 03_scripts/57_w9_open16_final.py@6da5c9f90a13d4949f250e949191de16993b398569302d9d8e74993555f2f140 | info.json | 20261214 (bootstrap) | 04_runs/EAG_W9_open16_final/ | COMPLETE | 2026-12-14 |
| EAG_W9_real02 | REAL02 (79 cases), emulated electrode loss, classical MAP; A stored vh, B reference from other vi frames | 03_scripts/61_w9_real02.py@31b8d9484d89ff8c630f24db8410b5a8768321f5a82f1944543418bb1a62bf3f | info.json | 20261214 (bootstrap) | 04_runs/EAG_W9_real02/ | COMPLETE | 2026-12-14 |
| EAG_W9_kit4_sink | Common-sink role contrast on original KIT4 data (post hoc) | 03_scripts/63_w9_kit4_sink.py@f64e7c13d7f1aa922677972587b5d6eee6d0f4dd5deabf77b5ae4e0ac6406400 | provenance.json | 20261214 | 04_runs/EAG_W9_kit4_sink/ | COMPLETE | 2026-12-14 |
| EAG_W9_TV_dev | TV Gauss-Newton grid on 4 training phantoms, lock (post hoc) | 03_scripts/50_tv_dev.py@128f40be13a6f39288f9ed780b691b3045f9586e14195c2e0eb1ef3ba45a6f81 | LOCK.json | none | 04_runs/EAG_W9_TV_dev/ | COMPLETE | 2026-12-14 |
| EAG_W9_TV_eval | Locked TV comparator on 21 levels and 168 masks (post hoc) | 03_scripts/51_tv_eval.py@402662843745b50c4595e53248e41e3190d2fdef2a9592470c2bc46f820f036b | LOCK.json | 42 (bootstrap) | 04_runs/EAG_W9_TV_eval/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_s42/43/44 | 16-electrode FC U-Nets, simulation only (post hoc) | 03_scripts/64_w9_net16_train.py@5a39521e61a21e270a382b0679d8146f5ea62cfebd68519e7cfcb710440d2ed6 | status.json | 42, 43, 44 | 04_runs/EAG_W9_net16_s42/43/44/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_eval | 16-electrode networks on three tanks (post hoc) | 03_scripts/65_w9_net16_eval.py@db6a004fa856b5a2aeaee2e54ed4bc2aa356a8ca73a6f40991a51685273aaaf5 | provenance.json | 20261214 | 04_runs/EAG_W9_net16_eval/ | COMPLETE | 2026-12-14 |
| EAG_W9_ft4 | Fine-tuning on 4 training phantoms (post hoc) | 03_scripts/66_w9_finetune4.py@1fba5015f83e11fa6e3bf780c83833cfe1fc9b932a7d9bae2cbe22b5b8dc338b | provenance.json | 42, 43, 44 | 04_runs/EAG_W9_ft4/ | COMPLETE | 2026-12-14 |
| EAG_W9_extra_summary | Pairwise table, 21 and 14 phantoms, mm errors (post hoc) | 03_scripts/67_w9_extra_summary.py@569969fd17d06b1f8525edd029117a6e7ad576fab85e20e20542dc794f6c5ca0 | provenance.json | 42 (bootstrap) | 04_runs/EAG_W9_extra_summary/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_vs_scale | W9 E5 train-only voltage scale (post hoc) | 03_scripts/69_w9_net16_vs_train.py@c9c1a55c7585b7b9ecf89504fa48808c48657a8f21899743226c4963a6a89917 | scale.json | N/A | 04_runs/EAG_W9_net16_vs_scale/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_vs_s42 | W9 E5 16-electrode network voltage-scaled (post hoc) | 03_scripts/69_w9_net16_vs_train.py@c9c1a55c7585b7b9ecf89504fa48808c48657a8f21899743226c4963a6a89917 | scale_used.json | 42 | 04_runs/EAG_W9_net16_vs_s42/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_vs_s43 | W9 E5 16-electrode network voltage-scaled (post hoc) | 03_scripts/69_w9_net16_vs_train.py@c9c1a55c7585b7b9ecf89504fa48808c48657a8f21899743226c4963a6a89917 | scale_used.json | 43 | 04_runs/EAG_W9_net16_vs_s43/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_vs_s44 | W9 E5 16-electrode network voltage-scaled (post hoc) | 03_scripts/69_w9_net16_vs_train.py@c9c1a55c7585b7b9ecf89504fa48808c48657a8f21899743226c4963a6a89917 | scale_used.json | 44 | 04_runs/EAG_W9_net16_vs_s44/ | COMPLETE | 2026-12-14 |
| EAG_W9_net16_vs_eval | W9 E5 voltage-scaled networks on three tanks (post hoc) | 03_scripts/70_w9_net16_vs_eval.py@53e5e5ef16a95c01080d8eee27544bc0334ab02d575d5c495444d8b44a93899b | provenance.json | 42, 43, 44; bootstrap 20261214 | 04_runs/EAG_W9_net16_vs_eval/ | COMPLETE | 2026-12-14 |
| EAG_W10_fig8 | W10 Fig. 8 with 16-electrode networks (E5) in panel d (post hoc) | 03_scripts/71_w10_fig8.py@2e196d23a0c7298e5ac618ac2bd7045c84b88130137d3e0c69111830d1118bd3 | provenance.json | N/A | 04_runs/EAG_W10_fig8/ | COMPLETE | 2026-12-15 |
| EAG_W10_matlab_data | W10 plotted data of Figs. 2-7 exported for a MATLAB redraw trial (kit4_deng_distance.csv added afterwards from distance.csv of EAG_W9_open16_final and EAG_W9_real02) | 03_scripts/72_w10_matlab_export.py@843f9fb2df687268c1c0384471540597e751600fe9042346bf3620fcf4227f18 | provenance.json | N/A | 04_runs/EAG_W10_matlab_data/ | COMPLETE | 2026-12-15 |
| EAG_W10_fig6_continuous | W10 Fig. 6 trial: network class probabilities and classical conductivity change before segmentation, six gallery cases (post hoc, display only) | 03_scripts/73_w10_fig6_continuous.py@ec807ae3d450dc0312d0a4b8709bad90c735bd1461bf0243b14503a2b60a8223 | provenance.json | 42 | 04_runs/EAG_W10_fig6_continuous/ | COMPLETE | 2026-12-15 |
| EAG_W13_gum | W13: Welch-Satterthwaite dof and correlated-gain variant of the uncertainty budget of D | 03_scripts/74_w13_gum_dof.py@a83d83a1f2c12d1f3047011e0d499f2af8a590b5251e42aad82b7ff1b9dfbf5b | gum_dof.json | - | 04_runs/EAG_W13_gum/ | COMPLETE | 2026-12-15 |
| EAG_MEAS_E01_disconnection | Physical electrode disconnection versus channel removal, own tank, Dec 2026 (post hoc) | 03_scripts/75_meas_e01_disconnection.py@58ae0f62f4a8a24cc5801947298ab17ec6bd3489138a0ba2d33c1949fbd32f06 | provenance.json | 42, 43, 44 (networks) | 04_runs/EAG_MEAS_E01_disconnection/ | COMPLETE | 2026-12-22 |
| EAG_W16_numbers | Localization medians and shares; uncertainty budget with jackknife calibration component (post hoc); registered late, 2026-12-22 | 03_scripts/w16_numbers.py@59e1c2a16167880b186d6c5914abae5394385b5e4fb8f1be1204208c7ef10e42 | provenance.json | N/A | 04_runs/EAG_W16_numbers/ | COMPLETE | 2026-12-18 |
| EAG_W16_figures | Article figures of W16; registered late, 2026-12-22 | 03_scripts/w16_figures.py@d90ff0817b2222ca77271aae0f7d4bd3915712705e9b063ee41c37e335d1c33e | provenance.json | N/A | 04_runs/EAG_W16_figures/ | COMPLETE | 2026-12-18 |
| EAG_W18_numbers | W18: budgets of the location effect E (mm) and of D (phantom component with n-1), within-n_L correlations, distance in diameters (exploratory) | 03_scripts/w18_numbers.py@2da54c6be910575d6bb3542d5801c1cef117f51723c73bc2d77e6fe5ade0e343 | provenance.json; plan 06_prereg/W18_NUMBERS_PLAN.md | bootstrap 18 | 04_runs/EAG_W18_numbers/ | COMPLETE | 2026-12-23 |
| EAG_W18_fig02 | W18 Fig. 2 with panels (d) and (e) | 03_scripts/w18_fig02.py@fcc0c51a0383a3b0f5ae19e557251aabc8ab4ff1afe140def85fdd83a32763f3 | provenance.json | bootstrap 1 | 04_runs/EAG_W18_fig02/ | COMPLETE | 2026-12-23 |
| EAG_W18_fig01_03 | W18 Figs. 1 and 3, smaller height | 03_scripts/w18_fig01_03.py@bce914a8871e2ee3875d1e8226226832dea239f36665eebe45e827a48b613cd1 | provenance.json | bootstrap 42 | 04_runs/EAG_W18_fig01_03/ | COMPLETE | 2026-12-23 |

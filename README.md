# Where Electrodes Fail Matters: Electrode-Availability Generalization in Learned EIT

Version: v1.1.0 (2026-11).

A single-network architecture processes arbitrary electrode subsets in electrical impedance tomography (EIT). The study examines electrode-location effects using optimal experimental design (OED) descriptors and contact/gain perturbation augmentation. It includes a pre-specified and SHA-256 hash-locked (not deposited in a public registry), one-shot sealed evaluation on the 21 KTC2023 evaluation phantoms, alongside simulation and exploratory 16-electrode analyses. Post hoc analyses (REV2) indicate that the benefit on measured data is associated with robustness to a global gain mismatch between simulation and the KTC2023 hardware. The sealed data and raw datasets are not distributed in this repository.

## Data sources

- KTC2023: https://zenodo.org/records/10986692 (version 3; corrected ground truth). Download the official Python implementation separately and place its modules under `scripts/ktc_vendor/` as required by the project scripts. The third-party KTC source is deliberately excluded from this repository.
- Correction: v1.0.0 mistakenly cited version 2 (https://zenodo.org/records/10418802); all reported results used version 3.
- Open 2D EIT dataset: https://fips.fi/open-datasets/eit-datasets/2d-electrical-impedance-tomography-dataset/ (arXiv:1704.01178); cases 1–22 were used.
- A separate 79-case tank dataset was obtained from Deng et al., *IEEE Transactions on Industrial Electronics* (2026), DOI: https://doi.org/10.1109/TIE.2026.3675106; request access from the original authors.

## Repository contents

- `scripts/`: selected top-level Python and MATLAB files, excluding backup copies and third-party modules.
- `prereg/`: preregistration documents and amendments.
- `records/`: frozen run registry, rules, Director records, and the generated release-hash appendix.
- `masks/`: mask batteries, canonical mapping, and OED descriptors.
- `calibration/`: frozen voltage-normalization parameters and simulation moments.
- `results/sealed/`: frozen scoring and sealing records, not raw sealed measurements.
- `results/sim/`: simulation gates and H2 summaries.
- `results/16el/`: 16-electrode exploratory comparison tables.
- `paper/W0/`, `paper/W0b/`: publication tables and figures.
- `release_assets/`: excluded from Git history; v1.0.0 contains checkpoints and contact libraries, and v1.1.0 adds four revision checkpoints.
- `results/rev1/`, `results/rev2/`: revision analysis tables, plots, and provenance (no raw datasets).

## Pipeline order

| Stage | Local script(s) included in this package |
|---|---|
| Masks | [`20c_x1_masks_oed.py`](scripts/20c_x1_masks_oed.py), [`13_a1_protocol_mechanism.py`](scripts/13_a1_protocol_mechanism.py) |
| Simulation | Not included among selected top-level scripts; inspect `scripts/`. |
| OED / mechanisms | [`04_oed_descriptors.py`](scripts/04_oed_descriptors.py), [`13_a1_protocol_mechanism.py`](scripts/13_a1_protocol_mechanism.py), [`20c_x1_masks_oed.py`](scripts/20c_x1_masks_oed.py) |
| Training | [`16_s_train.py`](scripts/16_s_train.py), [`21_x2_train.py`](scripts/21_x2_train.py) |
| Simulation evaluation | [`16b_s_evaluate.py`](scripts/16b_s_evaluate.py), [`21c_x2_evaluate_s42.py`](scripts/21c_x2_evaluate_s42.py) |
| H2 | [`16b_s_evaluate.py`](scripts/16b_s_evaluate.py), [`13_a1_protocol_mechanism.py`](scripts/13_a1_protocol_mechanism.py) |
| Sealed test | [`17_g4p_sealed_test.py`](scripts/17_g4p_sealed_test.py) |
| 16-electrode study | [`20c_x1_masks_oed.py`](scripts/20c_x1_masks_oed.py), [`21_x2_train.py`](scripts/21_x2_train.py), [`21c_x2_evaluate_s42.py`](scripts/21c_x2_evaluate_s42.py), [`24_x2r2_evaluate.py`](scripts/24_x2r2_evaluate.py) |
| Tables and figures | [`18_w0_consolidate.py`](scripts/18_w0_consolidate.py), [`18b_w0b_fixes.py`](scripts/18b_w0b_fixes.py) |

The scripts retain their original local project-relative assumptions. Reproduction may require obtaining the external datasets, third-party KTC implementation, and dependencies. This package does not claim executable end-to-end reproduction without those inputs.

## Revision analyses (v1.1.0)

All REV1 and REV2 analyses are **post hoc**. New training baselines use seed 42;
comparisons that reuse the previously frozen models also retain their original
seeds 42, 43, and 44 where applicable. The label post hoc does not imply
registration in a public preregistration registry.

| Folder | Analysis | Type | Main script |
|---|---|---|---|
| `results/rev1/EAG_REV_A_*` | REV_A: OED re-analysis and statistics | Post hoc | `scripts/26_rev_stats.py` |
| `results/rev1/EAG_REV_B_*` | REV_B: level-conditioned (LC) and random-perturbation (PA) baselines | Post hoc, new training seed 42 | `scripts/27_rev_oed.py` |
| `results/rev1/EAG_REV_C*` | REV_C: classical reference on masks and parity | Post hoc | `scripts/28_rev_classical_masks.py` |
| `results/rev1/EAG_REV_D_eval` | REV_D: evaluation including imputation, noise and timing | Post hoc | `scripts/30_rev_evaluate.py` |
| `results/rev1/EAG_REV_D2_detector` | REV_D2: fault detector | Post hoc | `scripts/30b_rev_detector.py` |
| `results/rev2/EAG_REV2_A_gain` | REV2_A: gain decomposition | Post hoc | `scripts/31c_rev2_gain_analysis_hf3.py` |
| `results/rev2/EAG_REV2_B_gainnorm` | REV2_B: inference-time gain normalisation | Post hoc | `scripts/32_rev2_gain_norm.py` |
| `results/rev2/EAG_REV2_C_*` | REV2_C: gain (GA) and gain+contact (GACA) training | Post hoc, new training seed 42 | `scripts/33_rev2_gain_train.py` |
| `results/rev2/EAG_REV2_D_stats` | REV2_D: GT v2/v3 sensitivity, all-background reference, BCa intervals, class-wise SSIM, pilot 2×2 and H2/G3 sensitivity | Post hoc | `scripts/34b_rev2_stats_hf2.py` |

The numbered script families for revisions are 26–30 (REV1) and 31–34 (REV2).
Generated fixes retain numbered suffixes while preserving earlier scripts.

## Preregistration and checksums

The project run registry is preserved as `records/RUN_REGISTRY.md`. A release-only appendix at its end records the SHA-256 hash of **each** preregistration file, without modifying the original project registry. The exact released-file hashes, including asset bytes, appear in `SHA256SUMS.txt` (the checksum file itself is excluded). The generated copy of `records/RUN_REGISTRY.md` differs from the project file by this appendix.

## Release assets (v1.0.0 and v1.1.0)

Weights and FEM contact-response libraries are attached to GitHub releases, not committed as Git files.
Verify each downloaded asset against its SHA-256 digest:

| Asset | Release | SHA-256 |
|---|---|---|
| `release_assets/EAG_M_M1_seed42_best.pt` | v1.0.0 | `a838649e399dbe0f596899a32aae997d8460b725aeba566bc29215556dee5319` |
| `release_assets/EAG_S05_B0_seed42_best.pt` | v1.0.0 | `e7f3433382dbec14ba0a3dffb998686a494a4a61c03532e575c35ff7f698cde1` |
| `release_assets/EAG_S_S-B_s42_best.pt` | v1.0.0 | `b39294717794749b079a49df6641bbfb6249429d191e2f9e1fe3304af69a3c25` |
| `release_assets/EAG_S_S-B_s43_best.pt` | v1.0.0 | `ba7eab03721eb5241340cfa00d24ace1c88665536f2617ea3b6526c4b54049a2` |
| `release_assets/EAG_S_S-B_s44_best.pt` | v1.0.0 | `a08f470e269b92424359c67f0bb6bb5a3bfd54a30648ea7372861360fdf0b3fd` |
| `release_assets/EAG_S_S-CA_s42_best.pt` | v1.0.0 | `aa458ac65de0c1f418aceca7ff0ffd6eae297d83cdab5f85eb010d1a4914a3ad` |
| `release_assets/EAG_S_S-CA_s43_best.pt` | v1.0.0 | `0e87c88a9340991f2d84bd957d774c44637cfe542131f7e1a90d1100aaa5a0a9` |
| `release_assets/EAG_S_S-CA_s44_best.pt` | v1.0.0 | `ffa69b61fd8a24c885125c0c4661248c029be3bcf8653202e2b03cb078e79a02` |
| `release_assets/EAG_S_S-T_s42_best.pt` | v1.0.0 | `cddbf3aeb4b9551d7532670a7eb84a0abc5f76834d98f14ae281366fd4e2eebe` |
| `release_assets/EAG_S_S-T_s43_best.pt` | v1.0.0 | `c1de80b637425f4022ce20898c763070cf213913524e976ae0abfd27833ccd1e` |
| `release_assets/EAG_S_S-T_s44_best.pt` | v1.0.0 | `356d6c3221e724420b5cf6a93226efafa31772f08912e497855b8b5f3e03ea25` |
| `release_assets/EAG_X2_B16_s42_best.pt` | v1.0.0 | `d43b7ceb4b602fd912fbcfc12ffe27d9563b0aa68ccb9a1dfeaec9608512dbfa` |
| `release_assets/EAG_X2_CA16_s42_best.pt` | v1.0.0 | `69152a69619e2aff031ea826310b04cbd44ea295f2b4432c032f1c92c839d6b0` |
| `release_assets/contact_library_16.mat` | v1.0.0 | `bbe352f0fa514a6cc6e72c0f8cd67fd59e1635271bb5d1ecfb93d30c661fb4c1` |
| `release_assets/library_phys.npz` | v1.0.0 | `7b030819cd2630fcc7cb0ca730cb9cd3f93221e284dc4f36e89ad96874a61f87` |
| `release_assets/EAG_REV2_C_GACA_s42_best.pt` | v1.1.0 | `ee77254e77a0dd22a7d524f26bf15f5545beddc821b6bbd45b3972175604a1ed` |
| `release_assets/EAG_REV2_C_GA_s42_best.pt` | v1.1.0 | `b06e94b27b7946afc0dce1ab8bd7c3b80b937dacec22443cfd2b44e2470c35b9` |
| `release_assets/EAG_REV_B_LC_s42_best.pt` | v1.1.0 | `6632264505918d9d50c835b1978bce0f1ce0fb6312b4510dafc0f8b139444cc1` |
| `release_assets/EAG_REV_B_PA_s42_best.pt` | v1.1.0 | `1356892a958c6a1f03673156ca44052cf6dbcdc5329dfa48caf75ff953445f4f` |

Automatically moved result files above 50 MB are listed in the release report and SHA256SUMS.txt.

## Software versions

Recorded Python interpreter: `not reported`. The Python package requirements are in `requirements.txt`; unreported versions remain unpinned.

## Citation

Article citation: **placeholder, update when the manuscript is published**.
Software: Nguyen Diep et al., *Where Electrodes Fail Matters: Electrode-Availability Generalization in Learned EIT*, v1.1.0, https://github.com/tuannguyen0511/EIT-EAG-Electrode-Availability.

## License

MIT for original repository contents. External datasets and third-party KTC modules retain their own terms. See `LICENSE`.

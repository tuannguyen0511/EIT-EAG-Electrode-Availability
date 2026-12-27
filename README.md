# A Location-Resolved Test Procedure for Electrical Impedance Tomography Reconstruction Under Emulated Electrode Loss

Version: v1.5.0 (2026-12-28).

A single-network architecture processes arbitrary electrode subsets in electrical impedance tomography (EIT). The study examines electrode-location effects using optimal experimental design (OED) descriptors and contact/gain perturbation augmentation. It includes a pre-specified and SHA-256 hash-locked (not deposited in a public registry), one-shot sealed evaluation on the 21 KTC2023 evaluation phantoms, alongside simulation and exploratory 16-electrode analyses. Exploratory analyses (REV2, REV3) found a frame-wide gain of up to 8% between the reference and object recordings of KTC2023. In the main analyses, electrode loss is emulated by channel removal; v1.3.0 adds a small test with physically disconnected electrodes (`results/e01/`). The sealed data and raw datasets are not distributed in this repository.

## AI support

Claude (Anthropic) supported the coding and the readability of the text. All content was checked and approved by the authors, who take full responsibility for it.

## How to read this repository

| Term in files | Meaning | Term in the article |
|---|---|---|
| `RUN_REGISTRY.md` | Log of every run: script hash, input hash, seed, output folder, date | not used |
| `DIRECTOR_*.md` | Internal decision records written between project stages with the support of Claude and approved by the authors. "Director" is the role in which Claude supported planning and internal review. | not used |
| `prereg/` | Plan files written before the corresponding evaluation; not registered externally | analysis plan, "planned" |
| post hoc | Analysis defined after the main evaluation | exploratory |
| sealed | The 21 KTC2023 evaluation phantoms, not processed before the plan was fixed | evaluation phantoms |
| REV1 to REV3, W0 to W18 | Successive internal revision rounds and manuscript versions | not used |
| S-CA | Network trained with electrode removal and on-current ("contact") perturbation | main network |
| S-B, S-T | Without perturbation; on-current channels excluded | no perturbation, channel exclusion |
| GA, GACA, AMP | Gain, gain + on-current, gain + amplitude perturbation | same names in words |
| NM, PA, LC, IMP | No mask input, random perturbation, level-conditioned, Gaussian imputation | same names in words |
| N0, N1 | Fixed calibration, gain-normalized input | same names in words |
| classical | KTC2023 reference algorithm | linearized reconstruction |
| C, R, D, P masks | Contiguous, random, dispersed, paired | same names in words |
| k | Number of lost electrodes | n_L |
| own tank, REAL01, REAL02 | Authors' 16-electrode tank, KIT4, Deng | tank A, KIT4, Deng |

The plan files entered this repository in commit `c90be52fd2664b8fb6a45ca7c4e8fa634f2d8260` (2026-11-14). Commit dates are set locally and are not an independent time stamp.

## Where each result of the article is stored

| Item | File(s) | Script |
|---|---|---|
| Figs. 1 to 5 as printed | `results/w18_6_figures/` (PDF, PNG, plotted values as CSV); `figdata.mat` collects the plotted data from the files listed below | `80_w18_6_matlab_export.py`, `fig_all_matlab.m` |
| Fig. 1 | `results/rev1/EAG_REV_A_oed/e10_single.csv`, `e10_pair.csv` | `27_rev_oed.py`, `w18_fig01_03.py` |
| Fig. 2, localization errors | `results/w9_w13/EAG_W9_own_tank/errors.csv`, `EAG_W9_open16_final/errors.csv`, `EAG_W9_net16_vs_eval/errors.csv` (tank A, KIT4); Deng: `results/deng_measured/` | 52, 57, 70, 77, 78, `w18_6_fig02.py` |
| Localization medians, shares, position groups | `results/w16/EAG_W16_numbers/localization.csv` | `w16_numbers.py` |
| Table II, physical disconnection | `results/e01/EAG_MEAS_E01_disconnection/pairs.csv`, `channels.csv`, `errors.csv` | `75_meas_e01_disconnection.py` |
| Fig. 3, Table III, results by challenge level | `results/rev3/EAG_REV3_C_eval/scores/<network>_s<seed>/mask_scores.csv`, `level_scores.csv`; `results/w9_w13/EAG_W9_TV_eval/scores.csv` | 39, 51, `w18_fig01_03.py` |
| Fig. 4 | `results/w9_w13/EAG_W10_fig6_continuous/fig6_continuous.mat`, `EAG_W10_matlab_data/fig6_gallery.mat` | 73, 72, `w16_figures.py` |
| Fig. 5 | `results/rev3/EAG_REV3_A2_gain/phantom_gain_S_25.csv`, `results/rev3/EAG_REV3_D_stats/resume_001/paired_contrasts.csv` | `w16_figures.py` |
| Added explained variance of the descriptors (text) | `results/sim/h2_decision.json`, `results/rev1/EAG_REV_A_stats/`, `results/rev3/EAG_REV3_D_stats/` | 26, 40 |
| Table IV, budgets of *E* and *D*; effect of 1 mm position shifts | `results/w18/EAG_W18_numbers/numbers.json`, folders `x+1mm` to `y-1mm`; components in `results/w16/EAG_W16_numbers/budget.json`, `results/rev3/EAG_REV3_D_uncertainty_HF2/`, `results/w9_w13/EAG_W9_own_tank/sensitivity_*/` | 40b, 52, `w16_numbers.py`, `w18_numbers.py` |
| Error against distance in tank diameters (Discussion) | `results/w18/EAG_W18_numbers/distance_diameters.csv` | `w18_numbers.py` |
| Rank correlations at a fixed number of lost electrodes; medians over phantoms; channel difference relative to the object signal | `results/w18/EAG_W18_numbers/numbers.json`, `masks.csv` | `w18_numbers.py` |
| 16-electrode segmentation networks (Discussion) | `results/16el/`; Deng: `results/deng_measured/EAG_MEAS_deng79_dice/` | 21, 21c, 22e, 79 |
| Distances in millimeters | `results/w9_w13/EAG_W9_extra_summary/mm_errors.csv` | 67 |
| Fine-tuning | `results/w9_w13/EAG_W9_ft4/` | 66 |
| Common-sink test on KIT4 | `results/w9_w13/EAG_W9_kit4_sink/` | 63 |
| Contact faults, detector | `results/rev1/EAG_REV_D2_detector/`, `results/rev1/EAG_REV_D_eval/` | 30, 30b |
| Added noise | `results/rev1/EAG_REV_D_eval/e7/` | 30 |
| Measurement chain | `results/rev3/EAG_REV3_A1_chain/` | 36 |

The uncertainty budget of v1.2.0 (`EAG_W13_gum`) used the population standard deviation for the calibration component. `EAG_W16_numbers` uses the jackknife standard error and replaces it. Its component for phantom sampling still came from a bootstrap within levels of three phantoms, which divides by *n* and is too small. `EAG_W18_numbers` uses *n* - 1 (0.0581 instead of 0.0475), so the expanded uncertainty of *D* is 0.17 instead of 0.15. The value of *D* and the conclusion do not change.

File names in `results/w16/EAG_W16_figures/` follow an earlier figure order; the table above gives the numbers used in the article. The article uses the MATLAB figures in `results/w18_6_figures/`. Earlier Python versions are in `results/w18/` (Figs. 1 to 3), in `results/deng_measured/EAG_W18_6_fig02/` (Fig. 2 with the measured Deng data), and as `fig05_gallery` and `fig03_gain` in `results/w16/EAG_W16_figures/` (Figs. 4 and 5).

## Data sources

- KTC2023: https://zenodo.org/records/10986692 (version 3; corrected ground truth). Download the official Python implementation separately and place its modules under `scripts/ktc_vendor/` as required by the project scripts. The third-party KTC source is deliberately excluded from this repository.
- Correction: v1.0.0 mistakenly cited version 2 (https://zenodo.org/records/10418802); all reported results used version 3.
- KIT4 2-D EIT dataset: https://fips.fi/open-datasets/eit-datasets/2d-electrical-impedance-tomography-dataset/ (arXiv:1704.01178); cases 1–22 were used.
- A separate 79-case tank dataset (Deng, IEEE DataPort, subscription required; see the reference list of the article) is associated with Deng et al., *IEEE Transactions on Industrial Electronics* (2026), DOI: https://doi.org/10.1109/TIE.2026.3675106; request access from the original authors.
- Correction (v1.5.0): up to v1.4.1 the Deng voltages were read from the label folders of the dataset, which hold forward-model simulations. The measured voltages are in the raw files `data/EIT1data1.txt` (object-free) and `EIT(n+1)data1.txt` (case n) and are now used.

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
- `results/rev3/`, `results/w9_w13/`, `results/w16/`, `results/w18/`: later analyses, including the 16-electrode tanks and the uncertainty budgets.
- `results/e01/`: physical electrode disconnection versus channel removal.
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

The project run registry is preserved as `records/RUN_REGISTRY.md`. The SHA-256 hash of every file, including the plan files, is listed in `SHA256SUMS.txt` (the checksum file itself is excluded). From v1.3.0 the hashes refer to the files as stored in Git (LF line endings). In earlier releases many text files were hashed with Windows line endings, so those hashes do not match a download from GitHub. On Windows, clone with `git -c core.autocrlf=false clone ...` before checking.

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

### v1.2.0 new release assets

| Asset | Release | SHA-256 |
|---|---|---|
| `release_assets/EAG_REV3_B_AMP_s42_best.pt` | v1.2.0 | `a467bc42d0d7b805fb1bb7cbf4f2fef87d82364c42d2938b5292a9ce8a1391e5` |
| `release_assets/EAG_REV3_B_AMP_s43_best.pt` | v1.2.0 | `a00f73243b253ba24792525d92d77c52753a07e192133d197f73acb5dc5f9927` |
| `release_assets/EAG_REV3_B_AMP_s44_best.pt` | v1.2.0 | `ac0e4ad4939bdb6b0ad10a6661c228ae12998d6fe4b0f9d3cba862001d6426dc` |
| `release_assets/EAG_REV3_B_GACA_s43_best.pt` | v1.2.0 | `5157bb55216acc84126420d51ebe436964053c0b9edde39b92371fa8e85a6438` |
| `release_assets/EAG_REV3_B_GACA_s44_best.pt` | v1.2.0 | `d9a1421eb5ed3bb8c28f616dd8da2104c96f6d62f519a35be2bd5abbb1b33375` |
| `release_assets/EAG_REV3_B_GA_s43_best.pt` | v1.2.0 | `322b835a8a61527e05db25e8ea763baa0285063fa76fa011e0ee43100ecd07ad` |
| `release_assets/EAG_REV3_B_GA_s44_best.pt` | v1.2.0 | `0612e8065724c1bb13b49023361e5987ecbd7dbcf0338abd894f72cc22ce5c3c` |
| `release_assets/EAG_REV3_B_LC_s43_best.pt` | v1.2.0 | `d2b4e06247ada92eead3611d38cedcb5095fd01d3a74746c177528a127b85f52` |
| `release_assets/EAG_REV3_B_LC_s44_best.pt` | v1.2.0 | `426fb912fe7e6c472dcf464da932d7c4c4a31b9c0f7f210e22953c86a9ec9e3a` |
| `release_assets/EAG_REV3_B_NM_s42_best.pt` | v1.2.0 | `37434dfbc9c0e2d508501f10454d3e34a80df01aa7b62bfb08f1f7be740b1426` |
| `release_assets/EAG_REV3_B_NM_s43_best.pt` | v1.2.0 | `768d8eddc390746c9adf830d15aab2d59cae85b6a74a927ee28365ca2fb8ddfb` |
| `release_assets/EAG_REV3_B_NM_s44_best.pt` | v1.2.0 | `038aadb56995ca8460580f64799a6f94c2fd955bc473cbe2f4bba6f443e2dd0b` |
| `release_assets/EAG_REV3_B_PA_s43_best.pt` | v1.2.0 | `aec464576d883ca8f1aafb7514f3b54a2371f24a3488ba7f2ec2293d6fc558c4` |
| `release_assets/EAG_REV3_B_PA_s44_best.pt` | v1.2.0 | `bb752e31a457de1a8bc6a203aaec033049e797584adf1720b163ebbdd68f23ad` |
| `release_assets/EAG_W9_ft4_GA_s42_N0.pt` | v1.2.0 | `29c37e4127a9b30bef0b15ce33894529f49cbb2acede64d1bad03039cc1d01ca` |
| `release_assets/EAG_W9_ft4_GA_s42_N1.pt` | v1.2.0 | `6303a0f8d0ea761b38e300eee60eaa9fd9bdca091e44e61aafe152b2d329dc8b` |
| `release_assets/EAG_W9_ft4_GA_s43_N0.pt` | v1.2.0 | `698164b3740206a2e3db07602f860cefdbcb720633cd413eb7f5859c5c0f110f` |
| `release_assets/EAG_W9_ft4_GA_s43_N1.pt` | v1.2.0 | `722dcd751963e33c6ee423caf88091ea67b053ae5e301131bd79775f8f628c81` |
| `release_assets/EAG_W9_ft4_GA_s44_N0.pt` | v1.2.0 | `f9848fa874bb140dce9655741e806f69f5abe40aba97fb84b61730fef79fc541` |
| `release_assets/EAG_W9_ft4_GA_s44_N1.pt` | v1.2.0 | `e3a667d706076e937a4994a65626a092379bfb55707c28f31334e8e339f7edc4` |
| `release_assets/EAG_W9_ft4_S-CA_s42_N0.pt` | v1.2.0 | `4d41dbaeacf0b828193416e0782c015b7e9958689308fb90ab1f9f013f5ea4bc` |
| `release_assets/EAG_W9_ft4_S-CA_s42_N1.pt` | v1.2.0 | `d6a7548857dec8669e533a25699ae84ddf46d566bf2c11397f2fe9ce2ea6fc1f` |
| `release_assets/EAG_W9_ft4_S-CA_s43_N0.pt` | v1.2.0 | `bf8707e49b7376af6d0d0d481ac056bc506d17221353867e27c497c6e63dd2c5` |
| `release_assets/EAG_W9_ft4_S-CA_s43_N1.pt` | v1.2.0 | `e6051fad7c7efd4b9802ee330e8ca5608fb9a361a9c432f58773b4280519ac6a` |
| `release_assets/EAG_W9_ft4_S-CA_s44_N0.pt` | v1.2.0 | `f1c09444f1729972f37696ee1da36e52a0a278df5b3b3d66759965e96e3399d8` |
| `release_assets/EAG_W9_ft4_S-CA_s44_N1.pt` | v1.2.0 | `ba6a039094d3a41dcb126ee7c83bece8145f0ca8ce21ed04f6d0e3fdb22c1270` |
| `release_assets/EAG_W9_net16_s42_best.pt` | v1.2.0 | `0bf46427446f48826305ab8b228ca399ca7e779873ba86d9d79ed55d92e10ff3` |
| `release_assets/EAG_W9_net16_s43_best.pt` | v1.2.0 | `213fa1c90153ace1dd72164713171fb013944d538c32a8eaf0497dd312007196` |
| `release_assets/EAG_W9_net16_s44_best.pt` | v1.2.0 | `28fd6142ae256a856f32166631ce25331332bf1a773aca3d55eba04fcd6844f1` |
| `release_assets/EAG_W9_net16_vs_s42_best.pt` | v1.2.0 | `1c568438d21a82fcbd24a47dcc856d8dc69412274da02334605ab58eaf5dd012` |
| `release_assets/EAG_W9_net16_vs_s43_best.pt` | v1.2.0 | `31bdf41694e0d074ca46597d47c69a1175d325dc0473fdef5459988c2ec81164` |
| `release_assets/EAG_W9_net16_vs_s44_best.pt` | v1.2.0 | `152d45aac2324341b7f814ed67cd849268f023143f7c3825d6ba246e528157f6` |
| `release_assets/oversized_results_v120.zip` | v1.2.0 | `fef2ed933e7886f43963593c4d41daf9b86346e9e68ea210f9362194eb52ff40` |

## Software versions

Recorded Python interpreter: `not reported`. The Python package requirements are in `requirements.txt`; unreported versions remain unpinned.

## Analyses added in v1.2.0

| Folder | Analysis | Type | Scripts |
|---|---|---|---|
| `results/rev3` | multi-seed baselines, evaluation, uncertainty, gain trace, OED audit | post hoc | 36–47 |
| `results/w9_w13` (TV) | nonlinear total-variation comparator | post hoc | 50, 51, 68 |
| own tank | own 16-electrode tank; electrode loss emulated by channel removal, no electrode physically disconnected; raw recordings on request | post hoc | 52–54, 58 |
| open 16-electrode data | KIT4 and Deng datasets | post hoc | 55–57, 59–63 |
| 16-electrode networks | networks trained for the 16-electrode tanks | post hoc | 64, 65, 69, 70 |
| fine-tuning | four-sample fine-tuning | post hoc | 66 |
| figures | paper figures | – | 48, 49, 67, 71–73 |
| GUM | uncertainty budget with Welch–Satterthwaite | post hoc | 74 |

## Analyses added in v1.3.0

| Folder | Analysis | Type | Scripts |
|---|---|---|---|
| `results/e01` | physical disconnection of two to four electrodes in the authors' 16-electrode tank, December 2026, compared with channel removal; per-pair errors, reconstructed images and channel differences. The plastic cylinder is 3-D printed (called acrylic, PK, in the plan and code). Raw recordings on request | exploratory; trial images were seen before the plan was written | 75 |
| `results/w16` | localization medians and shares, uncertainty budget with the jackknife calibration component, article figures | exploratory | `w16_numbers.py`, `w16_figures.py` |
| `results/rev3/EAG_REV3_C_eval/scores` | per-case scores missing from v1.2.0 | - | 39 |
| `prereg/W9_EXTRA_PLAN.md` | plan and log of the TV, 16-electrode network, KIT4 and fine-tuning analyses, missing from v1.2.0 | exploratory | 50, 51, 63-66, 69, 70 |

No new model weights: script 75 uses `EAG_W9_net16_vs_s42/43/44_best.pt` from v1.2.0.

## Analyses added in v1.4.0

| Folder | Analysis | Type | Scripts |
|---|---|---|---|
| `results/w18/EAG_W18_numbers` | uncertainty budget of the location effect in tank A (mm), corrected phantom component of the budget of *D*, descriptors at a fixed number of lost electrodes, error against distance in tank diameters, position shifts of 1 mm | exploratory; trial values were seen before the plan was written | `w18_numbers.py`, 52 |
| `results/w18/EAG_W18_fig02`, `EAG_W18_fig01_03` | Figs. 1 to 3 of the article | - | `w18_fig02.py`, `w18_fig01_03.py` |

No new model weights and no new measurements. Running `w18_numbers.py` in full needs the raw recordings of tank A, which are available on request. The 1 mm tolerance of the cylinder positions is an assumption; it was not measured.

## Analyses added in v1.5.0

| Folder | Analysis | Type | Scripts |
|---|---|---|---|
| `results/deng_measured/EAG_MEAS_deng79`, `EAG_MEAS_deng79_networks` | localization test on the measured Deng voltages, linearized reconstruction and networks; variant A: measured object-free reference (article), variant B: estimated reference | exploratory; plan written before any localization result | 77, 78 |
| `results/deng_measured/EAG_MEAS_deng79_dice` | Dice overlap of the 16-electrode segmentation network and the EIDORS one-step reconstruction on the same data | exploratory | 79, 79a |
| `results/deng_measured/EAG_W18_6_fig02` | data of Fig. 2(d) and (e) and a Python version of Fig. 2 | - | `w18_6_fig02.py` |
| `results/w18_6_figures` | Figs. 1 to 5 of the article, drawn in MATLAB from the saved results; no value was changed | - | 80, `fig_all_matlab.m` |

No new model weights; no network was trained. The scripts reproduce the earlier Deng results when they are given the earlier files.

## Citation

Article citation: **placeholder, update when the manuscript is published**.
Software: Nguyen Diep et al., *A Location-Resolved Test Procedure for Electrical Impedance Tomography Reconstruction Under Emulated Electrode Loss*, v1.5.0, https://github.com/tuannguyen0511/EIT-EAG-Electrode-Availability.

## License

MIT for original repository contents. External datasets and third-party KTC modules retain their own terms. See `LICENSE`.

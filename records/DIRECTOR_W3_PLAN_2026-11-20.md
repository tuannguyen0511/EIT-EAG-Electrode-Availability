# DIRECTOR W3 PLAN (2026-11-20): TIM revision without own hardware experiment
Skills read: ponytail, karpathy-guidelines, ieee-writing (transaction, abstract, introduction, experiments, ai-ml, engineering-logic), ieee-reviewer (criteria, scope/novelty/validity/data gates, harsh), ieee-experiment, ieee-figure-table, ieee-latex, ieee-polishing, manuscript-style-review-ieee, humanizer.
Official source checked: ieee-ims.org/publication/ieee-tim/authors (2026-11-20).

## 1. Strategy
No own experiment is possible (public KTC2023 data). TIM accepts existing-data papers only with
(a) adequate I&M discussion, (b) strong justification for no own experiment, (c) how the data were obtained and with what uncertainty,
(d) GUM/VIM-compliant terminology, (e) algorithm metrics not presented as instrument accuracy, (f) comparison with I&M literature,
(g) ML work must show how it improves measurement performance.
=> Reframe from "learned reconstruction benchmark" to "measurement-system reliability under electrode unavailability":
   electrode loss = measurement-system fault; mask battery = test procedure; location descriptors = electrode criticality for redundancy/maintenance;
   gain finding = sim-to-hardware calibration error source with a one-parameter correction.
Justification for no own experiment (one paragraph): KTC2023 is the only public 32-electrode tank set with sealed GT, a reference measurement per phantom and fixed hardware; it makes the 21 x 168 location-resolved test reproducible by any reader; electrode removal is applied as an exact subset of measured channels (no re-measurement artefacts); limitation stated (hardware open-circuit behaviour not observed).

## 2. Page budget (decision for Tuan)
Free limit 8 pages; each extra page USD 265 (220 IMS member). W2 = 13 pages (~8,700 words, 8 figures, 9 tables).
Option A (recommended): 10 pages main (~6,300 words, 6 figures, 5 tables) + Supplementary text file. Cost ~USD 530/440.
Option B: 8 pages (~4,800 words, 5 figures, 4 tables). Requires cutting I&M discussion or results that answer reviewers -> higher review risk.
Main must stay self-contained (TIM rule); supplement is reviewed but not edited by IEEE.

## 3. W3 structure and word budget (Option A)
Abstract 230 | Index Terms 5, alphabetical, remove "preregistration".
I Introduction 550: electrode loss as measurement fault; I&M literature on faulty-electrode detection/compensation and missing-data correction; gap = location-resolved evaluation; contribution paragraph (one sentence each).
II Measurement System and Data Provenance 450 (NEW): KTC2023 tank, 32 electrodes, injection/measurement protocol, reference measurement, data v3 (Zenodo 10986692), GT generation and v2->v3 correction, why no own experiment.
III Methods 1,300: electrode-loss model and mask battery (196/168, M121 noted); simulation; network and mask input; gain/contact perturbation (renamed); R1 calibration (one sentence, preprocessing); location descriptors; scoring, pre-specified hash-locked plan, statistics (BCa, Holm, LOFO).
IV Uncertainty Evaluation 350 (NEW, GUM): Type A = bootstrap over phantoms/masks; Type B = GT version (v2 vs v3 shift 0.03-0.05), per-phantom gain (0.924-1.045), calibration parameters; KTC score called "reconstruction score", never "accuracy".
V Results 2,300:
  A protocol roles/information loss (Fig. 1, orientation fixed)
  B simulation gates and location effect, incl. H2 sensitivity sentence + G3 without M121 (Fig. 2, Table II)
  C sealed test: all-background row, margins 0.03/0.05/0.08, BCa, class-wise SSIM, L1P3 corrected (Fig. 3, Table III)
  D arbitrary subsets on measured data (Fig. 4)
  E post hoc: source of the sim-to-hardware mismatch (REV2 A/B/C) + pilot 2x2 (Table IV with analysis-type column; Fig. 5 new gain figure)
  F simulated faults and fault flag, scoped "CEM with ideal voltage sensing"; noise and computation, full-pipeline timing (Table V)
VI Discussion 650: I&M implications (electrode criticality ranking, gain spread in training or gain normalisation at inference, fault flag); limitations (no own hardware, ideal sensing, 21 phantoms, single seed post hoc, mask-input architecture).
VII Conclusion 200 | Acknowledgment (funding moved to \thanks; AI disclosure) | Data/code availability (GitHub v1.1.0).
Figures (6): fig01 protocol map (redraw CCW), fig02 location effect, fig04 sealed test, fig05+06 merged arbitrary subsets, NEW gain-mechanism figure, fig07 gallery (with class-wise note). Moved: fig03 contact drift (replaced), fig08 16-electrode -> supplement.
Tables (5): I analysis plan and outcomes (compact, incl. failed/modified items), II simulation gates, III sealed test, IV post hoc analyses, V faults/noise/computation.
Supplement: S1 196-mask list; S2 hash-lock timeline; S3 16-electrode study; S4 H2 full sensitivity; S5 v2 rescoring; S6 class-wise per phantom; S7 pilot 2x2 detail; S8 classical timing; S9 per-channel calibration note; S10 GA/GACA per phantom.

## 4. Reviewer pre-emption map (internal review -> W3 location)
P0-01 [?] citations -> resolved bib, verify all 38 refs | P0-02 data v3, remove leaderboard rank sentence -> II, Data availability
P0-03 contact mechanism -> renamed, gain explanation V-E | P0-04 TIM scope -> I, II, IV, VI
P1-01 trivial baseline/margin -> V-C | P1-02 "pre-specified, hash-locked", no third-party registration -> III, Table I, S2
P1-03 H2 functional form -> V-B + S4 (honest: OED_D shares information with retained injections)
P1-04 G3 degenerate mask -> V-B | P1-05 fault model scope -> V-F wording + VI limitation
P1-06 baselines -> call comparator "KTC2023 reference reconstruction"; simplified level-conditioned net stated; gap to [4] discussed (gain mismatch)
P1-07 L1P3 -> V-C | P1-08 pilot 2x2 -> Table IV | P1-09 stats -> BCa/Holm/SNR definitions
P1-10 reproducibility -> hashes, code v1.1.0 | P1-11 AI disclosure -> Acknowledgment (truthful scope) | P1-12 overclaims -> humanizer + style skill
P1-13 sim parameters -> III + S | P1-14 mask-input limitation -> VI | P1-15 16-electrode -> supplement, no mechanism claims.
Residual risk (cannot be removed): no own hardware experiment -> desk-reject risk remains; mitigated by II + IV + VI. Fallback venue only if desk-rejected.

## 5. Work order
1 Tuan decisions (page option, AI disclosure scope, funding text, GitHub release) -> 2 Director drafts W3 main.tex + supplement.tex section by section (Intro/II/IV first) -> 3 new gain figure + fig01 redraw + merged fig05/06 (PNG, IEEE rules) -> 4 compile, page count -> 5 ieee-reviewer harsh self-review (separate agent, not the drafter) -> 6 manuscript-style-review-ieee AUDIT -> 7 fixes -> W3 release.
No new experiments. All numbers from accepted REV1/REV2 files only.

## 6. GitHub v1.1.0 (2026-11-20): ACCEPTED
Checked locally: commit 1cf20e6 on main; README cites KTC v3 + v2 correction; SHA256SUMS lists 4 new assets, GA/GACA digests match training_summary.csv; e-mail matches only inside pack-script scan patterns (no personal data). Remote asset digests to be confirmed by Tuan (gh release view v1.1.0 --json assets).
Data and Code Availability in W3: repository URL + release v1.1.0 (commit 1cf20e6). If W3 figure data are added later -> v1.1.1 and cite that.
AI disclosure: W2 Acknowledgment text kept unchanged. Funding \thanks unchanged.

# DIRECTOR ASSESSMENT — Internal pre-submission review (Review_TIM_Tuan_2026_FINAL.md, 18/11/2026)

Project: EIT_EAG · Manuscript W2 · Target IEEE TIM
Skills read: ponytail, karpathy-guidelines, ieee-response (router, stance, workflow, technical-error, review-quality, disagree-with-evidence, baseline, novelty, experiment, scope).
Method: every item classified as VALID / PARTIALLY VALID / NOT VALID (outdated or wrong). Key factual claims were re-checked read-only against the project files and the public KTC training data (no new training, no sealed tuning). Checks marked [D] were run by the Director today.

## 0. Bottom line

- The review is technically strong and mostly correct. 2 of the 4 P0 items are real scientific problems (P0-02 data version / leaderboard; P0-03 mechanism of the augmentation). P0-04 (TIM scope) is a real strategic risk. P0-01 is an artefact: the reviewer received a PDF compiled with the OLD refs.bib (17 refs, "[?]"); the current W2 (38 refs) has no undefined citation.
- The most important finding (P0-03) is CONFIRMED on raw data [D]: on training phantom 4 the relative voltage change is −7.60 % on the 284 on-current channels and −7.47 % on the 252 first-neighbour channels that carry no current. The complete electrode model predicts a much smaller response there for a contact change. The offset is a global multiplicative change (e.g. background conductivity / temperature or gain drift), not a contact drift. The augmentation still works empirically (+0.066 over no augmentation; random perturbation gives nothing), but its name and physical explanation in the paper are wrong and must be changed after control experiments.
- No numeric result in the paper was found wrong; the problems are interpretation, provenance and framing.

## 1. Verification log (Director, read-only)

| # | Review claim | Check | Result |
|---|---|---|---|
| D1 | P0-01 five "[?]" and 17 refs | Current W2 main.pdf: 38 refs, 0 undefined | Reviewer saw a stale Overleaf build (old refs.bib). Fix: upload current refs.bib |
| D2 | P0-02 data used = version 3, citation says v2 | refs.bib ktc2023data = v2 (10418802). Folder has EvaluationData_full (exists only in v3). GT files in EvaluationData and EvaluationData_full have identical SHA-256 → corrected v3 GT used | VALID. Cite v3 (10.5281/zenodo.10986692) |
| D3 | "checked against the official scores" | S01 audit compared the reimplementation with the official main.py outputs on the 4 TRAINING phantoms, not with the challenge table (6.50 in [3] Table 2) | VALID (wording). The 10.31 vs 6.50 gap is unexplained; reviewer reproduces 10.28 (v3 GT) and 9.69 (v2 GT) |
| D4 | P0-03 raw relative change, training phantom 4 | on-current −7.60 %, first-neighbour −7.47 % (median, |U_ref| ≥ 5 % max) | CONFIRMED |
| D5 | P1-04 G3 at k=8 driven by the zero-channel mask | M121 = family D, k=8, electrodes {1,5,…,29}. Family-mean range at k=8 (S-CA, 3 seeds): 0.117 with M121, 0.052 without | PARTIALLY VALID: range halves but stays > 0.02, G3 still passes. Report both |
| D6 | P1-07 L1 P3 failure description wrong | Pixel counts: GT class1 2904, class2 0; classical class1 5685; no-aug network class1 4354 + 364 false class2; aug network class1 4744 + 492 false class2 | VALID. Networks found the resistive object; score lost on false conductive pixels |
| D7 | P1-08 pilot 2×2 | Sealed means: pilot no-aug 0.539, pilot aug 0.512, 100k no-aug 0.491, 100k aug 0.557 | VALID. Report 2×2. Gain vs best no-aug model only +0.018 |
| D8 | P2-09 electrode orientation in Fig. 1a | electrode_centers.csv: e1 at 90°, e2 at 101.25° → counter-clockwise | VALID. My Fig. 1a is mirrored; redraw |
| D9 | P2-03 6.8 % vs 6.7 % | Run record: deviation 6.78 % (achieved 1.398×) | NOT AN ERROR (reviewer used rounded 1.40). Print 1.398 |
| D10 | P1-09(4) identical lower bound −0.042 in two CIs | levels −0.0422, masks −0.0417 | Coincidence; print 3 decimals |
| D11 | V19 +0.058/−0.037 are no-aug numbers | Table: 0.488−0.430, 0.615−0.652 | VALID (wording) |

## 2. Item-by-item assessment

Legend: V = valid, PV = partially valid, NV = not valid/outdated. Action owner: DIR (Director text/figures), EXE (executor task), TUAN (decision/lab).

### P0
| ID | Verdict | Reason | Action |
|---|---|---|---|
| P0-01 | NV (outdated build) | W2 has 38 refs incl. Adler 2004, Asfaw 2005, Hartinger 2009, Chen 2020 | TUAN: re-upload refs.bib to Overleaf. DIR: add DOIs for all refs |
| P0-02 | V | D2, D3. Leaderboard comparison mixes [3] Table 4 and [4] Table 2 and different GT versions | DIR: cite v3; state GT v3; rewrite "official" sentence to "reproduces the official code outputs on the training phantoms"; remove the ranking statement (11.70 vs 11.77) unless rescored on a common GT. EXE: rescore all sealed predictions with v2 GT as sensitivity |
| P0-03 | V (core) | D4 + reviewer's 25-phantom analysis (r = 0.997 between on-current and neighbour residuals). CEM predicts ≤ 23 % neighbour response for contact change | EXE (REV2-A): per-phantom gain g in physical units for 4 training + 21 sealed phantoms; joint fit {g, Δz}. EXE (REV2-B): controls — (a) inference-time gain normalisation ĝ (no retraining, apply to existing S-B and S-CA); (b) gain/background-conductivity augmentation training (1 seed, Rule 14). DIR: rename and rewrite II-D, III-C, III-E, Discussion after results |
| P0-04 | V (strategic) | TIM requires measurement-performance framing, GUM/VIM uncertainty, measurement chain; data-only papers need justification. No hardware experiment | DIR: add "Measurement system and data provenance" and "Uncertainty" subsections; replace "accuracy" by "KTC score". TUAN: decide hardware experiment (lab 16-electrode tank: physical disconnection + controlled conductivity/temperature change) or retarget journal |

### P1
| ID | Verdict | Action |
|---|---|---|
| P1-01 trivial baseline 0.319, margin rationale | V (important). KTC score gives 1 for an absent class; 13/21 phantoms single-class | EXE: all-background score per phantom (cheap). DIR: add row to Table III, report gain over trivial, state margin rationale + sensitivity 0.03/0.08 |
| P1-02 "preregistered" | V | DIR: "pre-specified, hash-locked analysis plan, not deposited in a public registry"; remove from Index Terms; full gate/hypothesis table (G1–G4′, H1–H2, P-X1–P-X3) in supplement |
| P1-03 H2 linear N_valid | V (methodological) | EXE: H2 with spline/log N_valid + injection rank, Freedman–Lane permutation; matched pairs same k and similar N_valid. DIR: report as sensitivity |
| P1-04 G3 k=8 | PV (D5) | DIR: report G3 with/without M121 |
| P1-05 fault model tautological | V | DIR: restrict wording "within CEM with ideal voltage sensing"; convert z to Ω for electrode area; limitation. Hardware test → TUAN |
| P1-06 baselines vs state of the art | PV. LC was requested by the first review; its failure outside levels is expected, keep as context not as a finding | DIR: call comparator "KTC2023 reference reconstruction"; frame LC as expected; discuss gap to [4] (P0-03 is the leading candidate) |
| P1-07 L1 P3 | V (D6) | EXE: class-wise SSIM for gallery cases. DIR: rewrite sentence |
| P1-08 pilot 2×2 | V (D7) | DIR: 2×2 in Table III; Discussion rewritten (augmentation helps only with large data; vs best no-aug +0.018) |
| P1-09 statistics (10 sub-items) | V for 1,2,5,6,7,8,9,10; NV for 4 (D10); 3 PV (BCa nice-to-have) | DIR: p as "≤ floor"; name Holm family; SNR definition; per-phantom×seed table in supplement. EXE: BCa CIs, TOST for P-X2 (optional) |
| P1-10 reproducibility details | V | DIR: Implementation-details table (s=0.0204, a=0.0159, b=1.3565, class weights, mesh, 13 val masks, D/P construction). TUAN/EXE: release v1.1.0 + Zenodo DOI |
| P1-11 AI disclosure | V | DIR: disclosure by section and extent (template R8, truthful); TUAN approves |
| P1-12 overclaims | V | DIR: apply R1-type rewrites |
| P1-13 inherited sim parameters | V | DIR: cite [4] for generator settings; discuss contrast and fixed background conductivity (links to P0-03) |
| P1-14 additive mask conditioning | V (supported by IMP 0.818 in sim) | DIR: limitation paragraph; FiLM/partial-conv as future work (no new training unless Tuan wants) |
| P1-15 16-electrode study weak | V | DIR: move to supplement, remove from mechanism argument (also saves ~1 page) |

### P2 / P3 (all quick text/figure fixes unless noted)
- Valid and to fix: P2-01, 02, 04, 05, 06 (score can be negative), 07 (OED_D units/nats, ranks only), 08 (electrode 2/32 asymmetry: open measurement chain), 09 (D8), 10, 11, 12 (classical can precompute per-mask matrix → drop timing comparison or qualify), 13 (hybrid → supplement), 14, 15, 16 (Dataset A mask procedure), 17 (uniform error-bar meaning), 18 (abstract fewer numbers; Related Work section), 19 (US spelling), 20 (bios: Tran "Senior Member" vs "member"; OSA→Optica; first-author PhD statement — TUAN confirm), 22 (length → 9–10 pages), P3-01…10.
- P2-03: not an error (D9).
- P2-21 vector figures: conflicts with Tuan's standing rule (LaTeX loads PNG). Keep PNG at 600 dpi but flatten alpha to RGB; keep PDF/SVG in bundle.
- Section 9 (AI traces A1–A16): valid. "in response to review" (II-H) must go; internal labels G2/G3/H2/P-X replaced by descriptive names; Table I → supplement; process-log sentences → supplement.
- Section 10.3 suggested references: useful; add only those actually used (Isaacson 1986 distinguishability, Kaipio 2004 optimal current patterns, Hyvönen 2014 electrode positions, Adler 2011 adjacent patterns, Cheng 1989 electrode models, Vilhunen/Heikkinen 2002 contact impedance, Nissinen 2008 approximation error, Wang 2004 SSIM, Otsu 1979, Piaggio 2012 non-inferiority, Freedman–Lane 1983). Their metadata came from Crossref per the reviewer; re-verify before adding.

## 3. Answers to the reviewer's questions (Section 15) from project records
1. Data: KTC v3 (EvaluationData_full present; GT identical in both folders). Training-phantom GT version: NOT VERIFIED (Codes_Python/GroundTruths); compare SHA with v3 release.
2. "Official scores": official main.py outputs on the 4 training phantoms (S01). Not the challenge table.
3. δ_e: per-injecting-electrode offset fitted to on-current channels in standardized space (M0). Non-on-current offsets were never inspected — the gap the reviewer found.
4. s = 0.0204; R1 a = 0.0159, b = 1.3565.
5. D/P construction in mask_battery_v1.json; zero-channel mask M121 = D, k = 8 (once). G3 included it; without it k=8 range 0.052 (still passes).
6. G1/G4/H1 exist in the protocol files; list in supplement.
7. Pilot with augmentation: 0.512.
8. Margin 0.05: fixed in the pilot gates; no written rationale found → must be argued post hoc (state honestly).
9. One seed for 16-el and REV1 models: PI decision (Rule 14, 13/11/2026).
10. p_Holm 0.0002: Holm over two descriptors (OED_D, OED_A), 10 000 permutations.
11. Release v1.0.0: reported published with 15 assets (GitHub); reviewer could not see it (rate limit). Re-check public visibility.
12. Independent recomputation: executor scripts with automatic reproduction gates; no author hand recomputation yet → do it for the key numbers.
13. No external review yet; the phrase came from the internal revision cycle → remove.

## 4. Proposed plan (for Tuan's decision)
Phase A (DIR, text/figures, no new experiments): all V/PV text items, Fig. 1a orientation, data provenance + uncertainty subsections, wording, AI disclosure, supplement split, length ≤ 10 pages.
Phase B (EXE, existing data, cheap, mostly CPU):
- REV2-A gain analysis in physical units (4 training + 21 sealed), joint {g, Δz} fit.
- REV2-B inference gain normalisation on existing S-B / S-CA (no training); gain augmentation (1 training, seed 42).
- REV2-C trivial baseline, class-wise SSIM, v2-GT rescoring, H2 flexible baseline + Freedman–Lane, G3 sensitivity, BCa CIs.
Phase C (TUAN, lab): physical electrode disconnection (injecting and measuring-only) + controlled conductivity/temperature change on the 16-electrode tank. Without Phase C, TIM scope risk stays high; alternative venues should then be considered.
Decisions needed from Tuan: (1) Phase C yes/no (and therefore TIM vs other journal); (2) Phase B training control with 1 seed (Rule 14) or 3 seeds as the reviewer asks; (3) approve renaming the augmentation if controls confirm the gain mechanism.

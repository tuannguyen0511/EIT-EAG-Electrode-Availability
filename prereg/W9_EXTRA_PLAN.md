# W9 extra analyses: plan (written 2026-12-14, before any result of these analyses)

All four are POST HOC with respect to the sealed KTC2023 test and are reported whatever their direction.
Known beforehand: sealed scores of all existing arms; the electrode-removal results of the three 16-electrode tanks
with the one-step method; the earlier single-seed 16-electrode networks (EAG_X2R2_eval) had a lower Dice than the classical
method on REAL01 and REAL02. KIT4 superposition residual on the empty frame was checked (1.2-1.3 % over all channels).

## E1. Common-sink effect in a second tank (script 63, run EAG_W9_kit4_sink)
Data: original KIT4 archive (Zenodo 1203914), cases 1.1-5.2 and the empty frame 1.0. Cases 6.x-8.x are not read.
Emulated KTC-like protocol on 16 electrodes: sinks s, s+4, s+8, s+12, each against the other seven electrodes of the same
parity (28 patterns), obtained from the 79 measured patterns by superposition (minimum-norm combination); 16 adjacent
differences; channels touching a current-carrying electrode excluded. Rotating s over 0-3 gives every electrode the roles
sink, ordinary injector and measuring only while object and distance stay the same.
Reconstruction: one-step MAP on linear differences; prior length and sd from EAG_W9_own_tank/settings.json; noise sd
0.03|V| + 0.003 max|V|; free common gain. Objects, registration and centroid rule as in script 57.
Loss sets: k=1 {e}, k=2 {e,e+8}, k=3 {e,e+4,e+8}.
PRIMARY: added localization error, sink minus ordinary injector, same electrodes, k=1,2,3, mean over cases with 95 % bootstrap
over 22 cases. SECONDARY: relative image change; the same contrast for the D-type information loss; rank of injections left;
measuring only. Sensitivity: noise floor 0.01 max|V|.

## E2. TV comparator (scripts 50, 51; runs EAG_W9_TV_dev, EAG_W9_TV_eval)
As in PASTE_TV_comparator.md. Settings are chosen on the four KTC training phantoms x 7 level masks and locked with a hash
before any evaluation file is read. Changes to the prompt are written in LOCK.json before stage 51.

## E3. Learned reconstruction in the three 16-electrode tanks (scripts 64, 65; runs EAG_W9_net16_*)
New FC U-Nets (same type as in the paper) trained on simulated data of the 2-D model of script 52 only, seeds 42-44, with random
electrode removal. Input: log-voltage ratios with their valid-channel median removed, plus mask. Target: signed inclusion map.
Training perturbations: channel noise, common gain, per-electrode contact-like errors; fixed before training and not changed
after tank data are seen. No fine-tuning and no calibration on tank data. One pilot run on simulated validation only may be
used to check that training converges. Measured data are opened by script 65 only, after the three seeds are complete.
PRIMARY: same quantities as for the one-step method (full error, near/far added error for k=1-4, near minus far, Spearman with
the variance ratio, block minus spread), mean of the three seeds, bootstrap over arrangements. SECONDARY: network minus one-step.

## E4. Fine-tuning of the KTC networks on the four training phantoms (script 66, run EAG_W9_ft4)
One recipe, taken from Denker et al. (2024): 1000 steps, learning rate 1e-6, on the four measured training phantoms, here with the
random electrode removal of the original training. Arms S-CA and GA, seeds 42-44, frozen calibration (N0) and gain normalization (N1).
No other recipe is tried. Scored once on the 21 level cases and 21 x 168 masks.
PRIMARY: fine-tuned minus original, and fine-tuned minus classical, paired bootstrap over 21 phantoms (percentile and BCa).

## Log
- 2026-12-14, E1: the first run was invalid. `Uel` already holds adjacent differences and the script differenced it again (model
  correlation of the empty frame -0.52, full error 29 mm = chance). Corrected before any valid result; a gate r > 0.99 was added.
  The invalid output is kept in EAG_W9_kit4_sink_INVALID_double_difference.
- 2026-12-14, E2: the first stage 51 run was stopped before any score was computed. Released level files hold NaN at removed channels,
  which the solver multiplied by zero weights. Removed channels are now set to zero before weighting. Settings unchanged, new lock.
- 2026-12-14: script 65 at first wrote into EAG_W9_real02 (variable OUT overwritten by the executed head of script 61) and replaced its errors.csv. The file was regenerated with script 61 in a temporary folder, checked against the untouched summary.csv, info.json and images.npz, and restored. Script 65 was corrected and run again; networks and analysis unchanged.


E5. Voltage scale for the 16-electrode networks (scripts 69, 70). Per-channel mean and SD of the clean simulated training inputs, ddof 0, clip 8, applied unchanged to the three tanks; networks retrained with seeds 42-44, all else as in E3. Known beforehand: the E3 results on the same tanks. Decided before any E5 result: the E5 networks are the ones reported in the paper, whatever the direction of the change, and the E3 networks are mentioned as the version without this step. PRIMARY quantities as in E3. SECONDARY: E5 minus E3, paired over cases.

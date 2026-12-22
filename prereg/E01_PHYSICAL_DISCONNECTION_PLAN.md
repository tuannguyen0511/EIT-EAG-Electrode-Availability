# E-01: physical electrode disconnection versus channel removal (analysis plan)
Written 2026-12-22, before script 75 was run. NOT a blind preregistration: quick-look linearized images and localization errors of all recordings had already been seen. Not seen before this plan: the network results, the channel-level comparison below for the 22 Dec session against its repeat floor, and the forward-model prediction. Label in the paper: post hoc.

Question. Does removing the affected channels from a complete measurement (emulation used in the paper) reproduce what happens when the electrodes are really disconnected?

Data (raw zip files, read only, SHA-256 recorded)
- Session S1, 22 Dec, 40-60 kHz, folder B: copper and acrylic cylinder at P1 (65 mm) and P3 (45 mm), all electrodes / 4+5 off / 12+13 off. 8 pairs. PRIMARY.
- Session S2, 19-22 Dec, three electrodes off (4-5-6 or 12-13-14), P1, P3, P6 (15 mm), one or two cylinders, and one recording with 1, 5, 9, 13 off. SECONDARY; band 40-50 kHz (common to all files).
References: each S1 recording uses the empty-tank frame of its own electrode state (B1, B2, B3). Emulated = complete recording and complete reference, channels dropped. S2 uses the one empty frame 20261221_115626 (complete electrodes); K4 uses 20261219_205710.
Exclusions fixed here: four recordings with RTIA 20 kOhm (reciprocity error >40%), replaced where part A repeats them; recordings 20261220_151242 to _163142 and empty frame _155132, whose impedances indicate exchanged leads 12-14 (not confirmed by the operator); 20261221_200638 (filed under the wrong state). Where the complete recording of an arrangement is excluded, the complete recording of the same arrangement of 22 Dec with its own empty frame is used.

Methods, unchanged from the paper: linearized reconstruction (script 52, prior 15 mm / 0.3, threshold 0.5) and the three reported 16-electrode networks (EAG_W9_net16_vs_s42/43/44, frozen input scale). No tuning on these recordings.

Quantities
1. Localization error, physical and emulated, per pair; difference; agreement on "estimate outside the cylinder" (error > 10 mm). Networks: mean over seeds for the error, majority for the outcome.
2. Channel level, retained channels: median absolute difference between log-voltage ratios of the physical and the emulated recording (S1). Floor: the same quantity between the first and the last recording of copper P3 with all electrodes (B1, B4), each with its own empty frame.
3. Empty tank: change of the retained voltages after disconnection (B2/B1, B3/B1) against the change with all electrodes (B4/B1); common factor removed.
4. Forward model: predicted change of the retained voltages when the metal of the lost electrodes no longer shunts the saline (contact admittance set to zero), same mesh.
Descriptive only. 8 pairs from 4 arrangements do not support a test or an interval; no equivalence claim.
Sensitivity: complete empty frame (B1) as reference for the physically disconnected S1 recordings.

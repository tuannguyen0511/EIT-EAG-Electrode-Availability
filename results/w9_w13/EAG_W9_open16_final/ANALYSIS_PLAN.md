# EAG_W9_open16: object-local effect of electrode loss on two open 16-electrode tanks (plan, 2026-12-14, before any result of this analysis)
Data: REAL01 cases 01-22 (UEF/KIT4, 280 mm tank; cases 23-35 stay unused, Rule 10) and REAL02 (79 cases, 210 mm tank). Both: adjacent drive and measurement, 208 channels, measured empty-tank reference.
Known beforehand: the cases were opened in X2 (exploratory, seed 42). There the OVERALL Dice showed almost no location effect beyond k (OED_D added R2 0.0145 in simulation; criterion not met). This analysis is therefore post hoc on opened data and asks a different question: the error at the object.
Fixed, copied unchanged from script 52 (own tank): FEM, prior length (relative to the radius) and amplitude, noise, free common gain, 50% threshold, masks, distance bins, bootstrap. Only differences: the reference is the measured empty tank, so no channel factor is estimated; d = log(vi/vh).
Objects: connected components (8-neighbour) of the 64 x 64 label; true position = component centroid; search region = pixels closer to this component than to the others; polarity = sign of the full-montage image averaged over the component.
Orientation of labels against the model: best of 16 rotations x 2 reflections at full montage, one transform per dataset; used for registration only.
Outcomes per dataset: O1 full-montage error (mm and % of radius) and control against labels of other cases; O2 added error, block within 1 step against at least 4 steps, k = 1-4; O3 Spearman with the model-predicted local variance ratio; O4 four adjacent against four spread.
Unit: the case. All outcomes are reported whatever their direction. No parameter will be changed after seeing them.

Changes after the first run (EAG_W9_open16, kept):
1. REAL01 stores the common empty-tank frame as vi_clean and the object frame as vh. The first run had them swapped; this flips the image sign only and leaves every position error unchanged.
2. REAL02 is excluded: every reciprocal pair in all 158 frames is exactly equal and the reference frame is exactly mirror symmetric, so the stored voltages are computed or symmetrized, not raw measurements. Its first-run results stay in EAG_W9_open16 (same direction as REAL01).

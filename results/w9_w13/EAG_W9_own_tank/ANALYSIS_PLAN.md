# EAG_W9_own_tank: analysis plan (written 2026-12-14, before any electrode-removal result)

Data (read-only): `231019.Contrast220khz/Contrast_final.xlsx` (38 two-object sheets) and `Contrast_final_1VAT.xlsx` (18 one-object sheets), salt water. `Meat.xlsx` is not analysed here (7 sheets, 2-3 per layout, too few to calibrate the channels). Images in the folder are not used.
Setup (Applied Sciences 2024, 14, 2141): 16 electrodes, adjacent drive and measurement, tank 160 mm, cylinders 20 mm, 1-220 kHz. 256 values per frequency = 16 x 16; the 48 channels touching the drive pair are dropped, 208 stay.

## Already known when this plan was written (exploratory)
- No empty-tank record exists in the workbooks. The published script used vh = 0.
- Sheet geometry was identified from the data at full montage: the number in the sheet name is the distance (cm) of the cylinder centre from the vertical axis; rows D4, D3, D2, D1 lie 0, 2, 4, 6 cm above the horizontal diameter; one-object sheets have the object on the left; two-object sheets are symmetric. Layout and materials agree with Fig. 1 of the article (left copper, right aluminium; mixed: left acrylic, right metal). An offset of 0 cm fitted best among -0.5...0.5 cm.
- The right (aluminium) cylinder changes from resistive to conductive with frequency, crossing zero near 20 kHz; acrylic stays constant from 5 to 60 kHz.
- No image with a removed electrode has been computed.

## Fixed choices
1. Frequency band: mean of 40-60 kHz (both metals conductive, acrylic constant).
2. Channel reference, leave-one-out: within each series (1Cu, 1PK, 1Al, 2metal, 2PK, MIX) the log channel factor is the mean over the OTHER sheets of log(measured) - log(model with the known objects, amplitudes fitted on those other sheets). The tested sheet never enters its own reference. Channels that contain a zero in the band are treated as missing for that sheet.
3. Reconstruction: one linear MAP step on log ratios, Gaussian smoothness prior, unknown common gain. Prior length and amplitude are chosen on simulated data only.
4. Location: centroid of pixels above 50% of the peak of the expected sign; in two-object sheets one half-plane per object. Error = distance to the known centre, mm.
5. Electrode loss: every drive and measurement pair containing the electrode is deleted. Masks: contiguous blocks of 1, 2, 3, 4 electrodes at all 16 positions; evenly spread pairs (8) and quadruples (4).
6. Unit of analysis: the sheet. Intervals: bootstrap over sheets (10 000).

## Outcomes
- P1: increase in location error (loss minus full) for blocks within 1 electrode step of the object against blocks at least 4 steps away, same k; paired by sheet.
- P2: rank correlation, within k, between the model-predicted loss of local information at the object (posterior variance ratio, no measured data) and the measured increase in location error.
- S1: contiguous against spread at k = 4. S2: results per material. S3: error against distance from the wall.
All outcomes are reported whatever their direction.

## Limits fixed in advance
Emulated loss, not a physical failure. Grid positions in one tank are repeated placements, not independent phantoms. Adjacent protocol: electrodes have equal roles, so the common-sink effect of the KTC protocol cannot be tested. The reference uses known positions of other sheets.

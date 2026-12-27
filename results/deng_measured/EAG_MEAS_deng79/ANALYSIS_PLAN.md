# EAG_MEAS_deng79: Deng data (79 cases) repeated on the measured voltages
Written 2026-12-27, before any localization result on the measured voltages was computed. Seen beforehand: reciprocity error (median 2.6 %, 1.9-6.0 %), correlation with the simulated files (median 0.87), range of vi/vh.
Reason: vh_clean/vi_clean in 01_data_real/REAL02_Deng_79 (runs EAG_W9_real02, EAG_W9_net16_*, EAG_W18_fig02, EAG_X2R2_eval) are EIDORS forward solutions, not measurements. Measured source: EIT1data1.txt (empty tank) and EIT(n+1)data1.txt.
Change: only the voltages (vh_raw, vi_raw). Labels, settings (own tank), masks, registration search, metrics, bootstrap seed and networks are those of scripts 61, 62 and 70. No parameter is chosen on these data.
Variant A (goes into the paper): reference = measured object-free frame, the same rule as for KIT4. Variant B: reference estimated from the other cases, the rule used so far because the stored vh was not measured; sensitivity check and like-for-like comparison with the old numbers.
Quantities: every Deng number in W18_5 (Sections II-B, IV-B, V, Fig. 2e, Dice in the Discussion). Reported whatever the direction. Old runs stay unchanged.
Regression check: the same code on the old files must return the old summary.csv.

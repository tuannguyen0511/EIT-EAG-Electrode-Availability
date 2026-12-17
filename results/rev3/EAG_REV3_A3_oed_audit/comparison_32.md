# REV3-A3b OED_D source discrepancy audit

All values are post hoc; no frozen file has been modified.

| Electrode | N_valid(a,b) | Mask row differences | CPU S04 A | CPU battery B | A3 GPU C | S04 frozen D | REV1 E10 | CPU E10 (0.745 S/m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1680, 1680 | 0 | 30.93636103 | 30.93636103 | 30.93599767 | NA | 34.62874628 | 34.62895807 |
| E2 | 2204, 2204 | 0 | 10.56809208 | 10.56809208 | 10.56817109 | NA | 11.86327712 | 11.86328180 |
| E3 | 2030, 2030 | 0 | 17.00067133 | 17.00067133 | 17.00083539 | NA | 19.73330963 | 19.73317511 |
| E4 | 2204, 2204 | 0 | 8.11225429 | 8.11225429 | 8.11237671 | NA | 9.19262009 | 9.19260251 |
| E5 | 2030, 2030 | 0 | 16.50064830 | 16.50064830 | 16.50098757 | NA | 19.14776556 | 19.14765977 |
| E6 | 2204, 2204 | 0 | 7.23083506 | 7.23083506 | 7.23091303 | NA | 8.19300508 | 8.19308613 |
| E7 | 2030, 2030 | 0 | 15.75101077 | 15.75101077 | 15.75117502 | NA | 18.17806323 | 18.17827631 |
| E8 | 2204, 2204 | 0 | 6.18579957 | 6.18579957 | 6.18590801 | NA | 7.04531486 | 7.04534758 |
| E9 | 1624, 1624 | 0 | 33.49821697 | 33.49821697 | 33.49801810 | NA | 37.48179493 | 37.48232176 |
| E10 | 2204, 2204 | 0 | 6.14562139 | 6.14562139 | 6.14569785 | NA | 7.00012176 | 7.00015195 |
| E11 | 2030, 2030 | 0 | 15.79883576 | 15.79883576 | 15.79883552 | NA | 18.22095681 | 18.22094871 |
| E12 | 2204, 2204 | 0 | 7.09208422 | 7.09208422 | 7.09209616 | NA | 8.03849344 | 8.03847170 |
| E13 | 2030, 2030 | 0 | 16.05916411 | 16.05916411 | 16.05892986 | NA | 18.63459949 | 18.63441808 |
| E14 | 2204, 2204 | 0 | 7.09146253 | 7.09146253 | 7.09150463 | NA | 8.05591064 | 8.05589776 |
| E15 | 2030, 2030 | 0 | 15.49433149 | 15.49433149 | 15.49430723 | NA | 17.88384589 | 17.88378756 |
| E16 | 2204, 2204 | 0 | 6.17408285 | 6.17408285 | 6.17398649 | NA | 7.02738167 | 7.02742104 |
| E17 | 1624, 1624 | 0 | 33.39507698 | 33.39507698 | 33.39500198 | NA | 37.36559679 | 37.36558358 |
| E18 | 2204, 2204 | 0 | 6.14985422 | 6.14985422 | 6.14977134 | NA | 7.00323054 | 7.00320248 |
| E19 | 2030, 2030 | 0 | 15.54749318 | 15.54749318 | 15.54746612 | NA | 17.94216554 | 17.94218905 |
| E20 | 2204, 2204 | 0 | 7.08774578 | 7.08774578 | 7.08755379 | NA | 8.04070900 | 8.04082188 |
| E21 | 2030, 2030 | 0 | 16.36966135 | 16.36966135 | 16.36930387 | NA | 18.97490027 | 18.97507598 |
| E22 | 2204, 2204 | 0 | 7.08753065 | 7.08753065 | 7.08734783 | NA | 8.04372073 | 8.04381340 |
| E23 | 2030, 2030 | 0 | 15.55128519 | 15.55128519 | 15.55088010 | NA | 17.94837426 | 17.94856118 |
| E24 | 2204, 2204 | 0 | 6.19944622 | 6.19944622 | 6.19925675 | NA | 7.05442014 | 7.05451216 |
| E25 | 1624, 1624 | 0 | 33.27902912 | 33.27902912 | 33.27850791 | NA | 37.24507835 | 37.24547691 |
| E26 | 2204, 2204 | 0 | 6.14810375 | 6.14810375 | 6.14791578 | NA | 6.99691966 | 6.99700651 |
| E27 | 2030, 2030 | 0 | 16.00933718 | 16.00933718 | 16.00902416 | NA | 18.44031826 | 18.44051879 |
| E28 | 2204, 2204 | 0 | 7.20377154 | 7.20377154 | 7.20357285 | NA | 8.16160793 | 8.16168544 |
| E29 | 2030, 2030 | 0 | 16.63214421 | 16.63214421 | 16.63228488 | NA | 19.26155249 | 19.26148095 |
| E30 | 2204, 2204 | 0 | 7.67332451 | 7.67332451 | 7.67336788 | NA | 8.81856341 | 8.81852166 |
| E31 | 2030, 2030 | 0 | 17.61469110 | 17.61469110 | 17.61498707 | NA | 20.38371359 | 20.38364608 |
| E32 | 2280, 2280 | 0 | 3.87736401 | 3.87736401 | 3.87733370 | NA | 4.47930071 | 4.47929872 |

**CAUSE = Jacobian**

S04 full-posterior frozen identity: FAIL (absolute threshold 0.0001; observed absolute difference 0.00152575908578).
A failure of the historical S04 numerical replay is NOT corrected by using the E10 0.745 S/m Jacobian.
The historical S04 prior matrix was not stored; its exact difference from the PC2-generated prior is unverified.
Frozen E10 error improvement factor when using 0.745 S/m: 9852.12894754.

REV1 E10 singles not reproduced by sigma 0.745 (E numbers): 1,3,4,5,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22,23,24,25,26,27,28,29,30,31
S04 stored singles not reproduced (E numbers): none or not stored
Max relative (a,b): 0
Max relative (b,d S04): NOT_AVAILABLE (no stored S04 singles)
Max relative (b,REV1 E10): 0.138478458645
Max relative (CPU 0.745,REV1 E10): 1.40556888143e-05
S04 frozen battery validation max relative: 2.48944019619e-05

## Source definitions
S04 and A3 K: homogeneous Jacobian conductivity 1.0 S/m.
REV1 E10: homogeneous Jacobian conductivity 0.745 S/m, with the S04 prior and noise model.
Historical S04 full/prior frozen parity failures are quantified in s04_numerical_fingerprint.json; no tolerance was relaxed.
S04 battery does not necessarily contain any single-electrode mask. No frozen S04 single values are imputed.
Masks (a,b) are computed using the frozen injection-major S04 physical-mask rule. If E_off=[e] is not stored, b is a derived comparison, not an observed frozen mask.

## Stage diagnostics
See stage_comparison.csv for E1, E2, E3, E9, E32. The GPU-to-CPU Cholesky comparison uses an identical CPU-built matrix.
mask_row_differences.csv records all differing rows and electrode roles.

# REV3-R independent comparison

post hoc (REV3), no model selection on sealed data

Main cohort: KTC-eval21. Training phantoms are separate. Relative differences use rounded reviewer log values; very small reviewer values can inflate the percentage. Raw ratios are intentionally not R1 normalized. No model was refitted. Reviewer reference logs are the attached expected logs. G4P classical is the primary comparator; REV-C classical and S-CA are reported separately, with no pooling or substitution.

Potential differences: dense quadratic versus reviewer linear-triangle FEM, nodal GT vote versus element labels, sparse S04 OED versus reviewer dense OED, reviewer reconstruction versus project comparator. Rankings are reported separately; these methodological differences are candidates, not proven causal explanations.

## residual_gain

| cohort | case | metric | project_value | reviewer_value | relative_difference_pct | absolute_difference | verdict | reviewer_source |
|---|---|---|---|---|---|---|---|---|
| train4 | train1 | q_on_current_pct | -0.7529 | -0.8200 | 8.1824 | 0.0671 | agree within 20 % | n1 scenario A |
| train4 | train1 | q_neighbour_1_pct | -0.6633 | -1.0100 | 34.3228 | 0.3467 | disagree | n1 scenario A |
| train4 | train1 | q_neighbour_2_pct | -0.7038 | -1.0900 | 35.4334 | 0.3862 | disagree | n1 scenario A |
| train4 | train1 | q_far_big_pct | 0.1431 | -0.5300 | 127.0050 | 0.6731 | disagree | n1 scenario A |
| train4 | train1 | q_far_all_pct | 0.3492 | -0.7500 | 146.5664 | 1.0992 | disagree | n1 scenario A |
| train4 | train1 | gain_median_big | 0.9938 | 0.9916 | 0.2208 | 0.0022 | agree within 5 % | n1 scenario A |
| train4 | train1 | gain_ls_abs | 0.9910 | 0.9907 | 0.0253 | 0.0003 | agree within 5 % | n1 scenario A |
| train4 | train1 | gain_mean_relative_big | 1.0066 | 0.9935 | 1.3216 | 0.0131 | agree within 5 % | n1 scenario A |
| train4 | train2 | q_on_current_pct | -0.0354 | -0.1100 | 67.7920 | 0.0746 | disagree | n1 scenario A |
| train4 | train2 | q_neighbour_1_pct | 0.1008 | 0.0200 | 403.8534 | 0.0808 | disagree | n1 scenario A |
| train4 | train2 | q_neighbour_2_pct | 0.3239 | 0.2300 | 40.8233 | 0.0939 | disagree | n1 scenario A |
| train4 | train2 | q_far_big_pct | 1.1461 | 0.5500 | 108.3828 | 0.5961 | disagree | n1 scenario A |
| train4 | train2 | q_far_all_pct | 1.1907 | 0.6800 | 75.1078 | 0.5107 | disagree | n1 scenario A |
| train4 | train2 | gain_median_big | 1.0020 | 1.0006 | 0.1433 | 0.0014 | agree within 5 % | n1 scenario A |
| train4 | train2 | gain_ls_abs | 1.0015 | 0.9994 | 0.2055 | 0.0021 | agree within 5 % | n1 scenario A |
| train4 | train2 | gain_mean_relative_big | 1.0203 | 1.0081 | 1.2104 | 0.0122 | agree within 5 % | n1 scenario A |
| train4 | train3 | q_on_current_pct | -2.2661 | -2.2700 | 0.1700 | 0.0039 | agree within 5 % | n1 scenario A |
| train4 | train3 | q_neighbour_1_pct | -2.3656 | -2.4000 | 1.4333 | 0.0344 | agree within 5 % | n1 scenario A |
| train4 | train3 | q_neighbour_2_pct | -2.0313 | -2.3100 | 12.0653 | 0.2787 | agree within 20 % | n1 scenario A |
| train4 | train3 | q_far_big_pct | -0.1270 | -1.5000 | 91.5357 | 1.3730 | disagree | n1 scenario A |
| train4 | train3 | q_far_all_pct | -0.1345 | -1.4200 | 90.5278 | 1.2855 | disagree | n1 scenario A |
| train4 | train3 | gain_median_big | 0.9803 | 0.9782 | 0.2152 | 0.0021 | agree within 5 % | n1 scenario A |
| train4 | train3 | gain_ls_abs | 0.9791 | 0.9781 | 0.0995 | 0.0010 | agree within 5 % | n1 scenario A |
| train4 | train3 | gain_mean_relative_big | 1.0150 | 1.0000 | 1.4999 | 0.0150 | agree within 5 % | n1 scenario A |
| train4 | train4 | q_on_current_pct | -7.7840 | -7.7500 | 0.4393 | 0.0340 | agree within 5 % | n1 scenario A |
| train4 | train4 | q_neighbour_1_pct | -8.0804 | -8.1000 | 0.2424 | 0.0196 | agree within 5 % | n1 scenario A |
| train4 | train4 | q_neighbour_2_pct | -7.8718 | -7.9500 | 0.9833 | 0.0782 | agree within 5 % | n1 scenario A |
| train4 | train4 | q_far_big_pct | -7.3907 | -7.7000 | 4.0167 | 0.3093 | agree within 5 % | n1 scenario A |
| train4 | train4 | q_far_all_pct | -7.4509 | -7.7700 | 4.1063 | 0.3191 | agree within 5 % | n1 scenario A |
| train4 | train4 | gain_median_big | 0.9225 | 0.9215 | 0.1062 | 0.0010 | agree within 5 % | n1 scenario A |
| train4 | train4 | gain_ls_abs | 0.9220 | 0.9215 | 0.0561 | 0.0005 | agree within 5 % | n1 scenario A |
| train4 | train4 | gain_mean_relative_big | 0.9202 | 0.9184 | 0.1923 | 0.0018 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | q_on_current_pct | -1.0437 | -1.0500 | 0.5970 | 0.0063 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | q_neighbour_1_pct | -1.2301 | -1.2300 | 0.0055 | 0.0001 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | q_neighbour_2_pct | -1.2887 | -1.2400 | 3.9293 | 0.0487 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | q_far_big_pct | -1.1944 | -1.1100 | 7.6075 | 0.0844 | agree within 20 % | n1 scenario A |
| eval21 | L1P1 | q_far_all_pct | -1.2486 | -1.2000 | 4.0493 | 0.0486 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | gain_median_big | 0.9885 | 0.9888 | 0.0330 | 0.0003 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | gain_ls_abs | 0.9890 | 0.9889 | 0.0109 | 0.0001 | agree within 5 % | n1 scenario A |
| eval21 | L1P1 | gain_mean_relative_big | 0.9866 | 0.9875 | 0.0899 | 0.0009 | agree within 5 % | n1 scenario A |
| eval21 | L1P2 | q_on_current_pct | 0.2617 | 0.2600 | 0.6395 | 0.0017 | agree within 5 % | n1 scenario A |
| eval21 | L1P2 | q_neighbour_1_pct | 0.3851 | 0.3000 | 28.3698 | 0.0851 | disagree | n1 scenario A |
| eval21 | L1P2 | q_neighbour_2_pct | 0.4271 | 0.3600 | 18.6379 | 0.0671 | agree within 20 % | n1 scenario A |
| eval21 | L1P2 | q_far_big_pct | 1.4457 | 0.6500 | 122.4161 | 0.7957 | disagree | n1 scenario A |
| eval21 | L1P2 | q_far_all_pct | 1.2157 | 0.5500 | 121.0421 | 0.6657 | disagree | n1 scenario A |
| eval21 | L1P2 | gain_median_big | 1.0055 | 1.0036 | 0.1906 | 0.0019 | agree within 5 % | n1 scenario A |
| eval21 | L1P2 | gain_ls_abs | 1.0063 | 1.0054 | 0.0896 | 0.0009 | agree within 5 % | n1 scenario A |
| eval21 | L1P2 | gain_mean_relative_big | 1.0431 | 1.0285 | 1.4154 | 0.0146 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | q_on_current_pct | -7.6929 | -7.6900 | 0.0375 | 0.0029 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | q_neighbour_1_pct | -8.0011 | -8.0000 | 0.0139 | 0.0011 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | q_neighbour_2_pct | -7.9457 | -7.9800 | 0.4295 | 0.0343 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | q_far_big_pct | -7.5427 | -7.7900 | 3.1745 | 0.2473 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | q_far_all_pct | -7.7506 | -7.9400 | 2.3859 | 0.1894 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | gain_median_big | 0.9225 | 0.9218 | 0.0765 | 0.0007 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | gain_ls_abs | 0.9241 | 0.9240 | 0.0156 | 0.0001 | agree within 5 % | n1 scenario A |
| eval21 | L1P3 | gain_mean_relative_big | 0.9238 | 0.9233 | 0.0512 | 0.0005 | agree within 5 % | n1 scenario A |
| eval21 | L2P1 | q_on_current_pct | -0.4766 | -0.5000 | 4.6888 | 0.0234 | agree within 5 % | n1 scenario A |
| eval21 | L2P1 | q_neighbour_1_pct | -0.3450 | -0.4100 | 15.8426 | 0.0650 | agree within 20 % | n1 scenario A |
| eval21 | L2P1 | q_neighbour_2_pct | -0.1936 | -0.3100 | 37.5547 | 0.1164 | disagree | n1 scenario A |
| eval21 | L2P1 | q_far_big_pct | 0.9354 | -0.0200 | 4776.9077 | 0.9554 | disagree | n1 scenario A |
| eval21 | L2P1 | q_far_all_pct | 0.9012 | 0.0500 | 1702.3110 | 0.8512 | disagree | n1 scenario A |
| eval21 | L2P1 | gain_median_big | 0.9978 | 0.9961 | 0.1702 | 0.0017 | agree within 5 % | n1 scenario A |
| eval21 | L2P1 | gain_ls_abs | 0.9962 | 0.9954 | 0.0772 | 0.0008 | agree within 5 % | n1 scenario A |
| eval21 | L2P1 | gain_mean_relative_big | 1.0136 | 1.0045 | 0.9104 | 0.0091 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | q_on_current_pct | -6.5197 | -6.5300 | 0.1582 | 0.0103 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | q_neighbour_1_pct | -6.5587 | -6.6800 | 1.8161 | 0.1213 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | q_neighbour_2_pct | -6.3385 | -6.5400 | 3.0813 | 0.2015 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | q_far_big_pct | -5.1127 | -5.9400 | 13.9284 | 0.8273 | agree within 20 % | n1 scenario A |
| eval21 | L2P2 | q_far_all_pct | -5.5282 | -6.2100 | 10.9786 | 0.6818 | agree within 20 % | n1 scenario A |
| eval21 | L2P2 | gain_median_big | 0.9380 | 0.9358 | 0.2347 | 0.0022 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | gain_ls_abs | 0.9413 | 0.9390 | 0.2455 | 0.0023 | agree within 5 % | n1 scenario A |
| eval21 | L2P2 | gain_mean_relative_big | 0.9519 | 0.9443 | 0.8049 | 0.0076 | agree within 5 % | n1 scenario A |
| eval21 | L2P3 | q_on_current_pct | -0.7532 | -0.7600 | 0.8942 | 0.0068 | agree within 5 % | n1 scenario A |
| eval21 | L2P3 | q_neighbour_1_pct | -0.6842 | -0.8200 | 16.5631 | 0.1358 | agree within 20 % | n1 scenario A |
| eval21 | L2P3 | q_neighbour_2_pct | 0.1168 | -0.5600 | 120.8639 | 0.6768 | disagree | n1 scenario A |
| eval21 | L2P3 | q_far_big_pct | 3.3454 | 0.3500 | 855.8168 | 2.9954 | disagree | n1 scenario A |
| eval21 | L2P3 | q_far_all_pct | 3.2730 | 0.3400 | 862.6471 | 2.9330 | disagree | n1 scenario A |
| eval21 | L2P3 | gain_median_big | 1.0016 | 0.9943 | 0.7346 | 0.0073 | agree within 5 % | n1 scenario A |
| eval21 | L2P3 | gain_ls_abs | 0.9956 | 0.9934 | 0.2210 | 0.0022 | agree within 5 % | n1 scenario A |
| eval21 | L2P3 | gain_mean_relative_big | 1.0385 | 1.0144 | 2.3788 | 0.0241 | agree within 5 % | n1 scenario A |
| eval21 | L3P1 | q_on_current_pct | -6.3028 | -6.3100 | 0.1143 | 0.0072 | agree within 5 % | n1 scenario A |
| eval21 | L3P1 | q_neighbour_1_pct | -6.0721 | -6.3000 | 3.6180 | 0.2279 | agree within 5 % | n1 scenario A |
| eval21 | L3P1 | q_neighbour_2_pct | -5.0158 | -5.6300 | 10.9091 | 0.6142 | agree within 20 % | n1 scenario A |
| eval21 | L3P1 | q_far_big_pct | -3.3104 | -5.3200 | 37.7736 | 2.0096 | disagree | n1 scenario A |
| eval21 | L3P1 | q_far_all_pct | -3.7612 | -5.4200 | 30.6055 | 1.6588 | disagree | n1 scenario A |
| eval21 | L3P1 | gain_median_big | 0.9451 | 0.9386 | 0.6952 | 0.0065 | agree within 5 % | n1 scenario A |
| eval21 | L3P1 | gain_ls_abs | 0.9468 | 0.9413 | 0.5881 | 0.0055 | agree within 5 % | n1 scenario A |
| eval21 | L3P1 | gain_mean_relative_big | 0.9558 | 0.9424 | 1.4229 | 0.0134 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | q_on_current_pct | -1.4472 | -1.4300 | 1.2044 | 0.0172 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | q_neighbour_1_pct | -1.6918 | -1.6800 | 0.7047 | 0.0118 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | q_neighbour_2_pct | -2.3627 | -2.3500 | 0.5399 | 0.0127 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | q_far_big_pct | -6.2569 | -6.2500 | 0.1109 | 0.0069 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | q_far_all_pct | -6.6241 | -6.4000 | 3.5013 | 0.2241 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | gain_median_big | 0.9738 | 0.9731 | 0.0766 | 0.0007 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | gain_ls_abs | 0.9742 | 0.9733 | 0.0902 | 0.0009 | agree within 5 % | n1 scenario A |
| eval21 | L3P2 | gain_mean_relative_big | 0.9571 | 0.9575 | 0.0428 | 0.0004 | agree within 5 % | n1 scenario A |
| eval21 | L3P3 | q_on_current_pct | -1.1300 | -1.1400 | 0.8804 | 0.0100 | agree within 5 % | n1 scenario A |
| eval21 | L3P3 | q_neighbour_1_pct | -1.1294 | -1.1500 | 1.7909 | 0.0206 | agree within 5 % | n1 scenario A |
| eval21 | L3P3 | q_neighbour_2_pct | -1.0919 | -1.1600 | 5.8696 | 0.0681 | agree within 20 % | n1 scenario A |
| eval21 | L3P3 | q_far_big_pct | -0.7825 | -1.0500 | 25.4732 | 0.2675 | disagree | n1 scenario A |
| eval21 | L3P3 | q_far_all_pct | -0.7856 | -1.0200 | 22.9833 | 0.2344 | disagree | n1 scenario A |
| eval21 | L3P3 | gain_median_big | 0.9894 | 0.9887 | 0.0726 | 0.0007 | agree within 5 % | n1 scenario A |
| eval21 | L3P3 | gain_ls_abs | 0.9890 | 0.9887 | 0.0338 | 0.0003 | agree within 5 % | n1 scenario A |
| eval21 | L3P3 | gain_mean_relative_big | 0.9931 | 0.9905 | 0.2595 | 0.0026 | agree within 5 % | n1 scenario A |
| eval21 | L4P1 | q_on_current_pct | -2.0073 | -2.0500 | 2.0813 | 0.0427 | agree within 5 % | n1 scenario A |
| eval21 | L4P1 | q_neighbour_1_pct | -1.6278 | -1.9500 | 16.5217 | 0.3222 | agree within 20 % | n1 scenario A |
| eval21 | L4P1 | q_neighbour_2_pct | -1.1009 | -1.8100 | 39.1752 | 0.7091 | disagree | n1 scenario A |
| eval21 | L4P1 | q_far_big_pct | -0.4416 | -1.6200 | 72.7426 | 1.1784 | disagree | n1 scenario A |
| eval21 | L4P1 | q_far_all_pct | -0.8101 | -1.9800 | 59.0867 | 1.1699 | disagree | n1 scenario A |
| eval21 | L4P1 | gain_median_big | 0.9850 | 0.9806 | 0.4530 | 0.0044 | agree within 5 % | n1 scenario A |
| eval21 | L4P1 | gain_ls_abs | 0.9811 | 0.9791 | 0.1996 | 0.0020 | agree within 5 % | n1 scenario A |
| eval21 | L4P1 | gain_mean_relative_big | 0.9910 | 0.9795 | 1.1745 | 0.0115 | agree within 5 % | n1 scenario A |
| eval21 | L4P2 | q_on_current_pct | -1.8308 | -1.8200 | 0.5941 | 0.0108 | agree within 5 % | n1 scenario A |
| eval21 | L4P2 | q_neighbour_1_pct | -1.7903 | -1.8700 | 4.2600 | 0.0797 | agree within 5 % | n1 scenario A |
| eval21 | L4P2 | q_neighbour_2_pct | -1.5025 | -1.8200 | 17.4463 | 0.3175 | agree within 20 % | n1 scenario A |
| eval21 | L4P2 | q_far_big_pct | -0.9158 | -1.8200 | 49.6821 | 0.9042 | disagree | n1 scenario A |
| eval21 | L4P2 | q_far_all_pct | -0.9230 | -1.9900 | 53.6201 | 1.0670 | disagree | n1 scenario A |
| eval21 | L4P2 | gain_median_big | 0.9846 | 0.9818 | 0.2863 | 0.0028 | agree within 5 % | n1 scenario A |
| eval21 | L4P2 | gain_ls_abs | 0.9838 | 0.9821 | 0.1775 | 0.0017 | agree within 5 % | n1 scenario A |
| eval21 | L4P2 | gain_mean_relative_big | 0.9873 | 0.9807 | 0.6679 | 0.0066 | agree within 5 % | n1 scenario A |
| eval21 | L4P3 | q_on_current_pct | -4.0846 | -4.1200 | 0.8586 | 0.0354 | agree within 5 % | n1 scenario A |
| eval21 | L4P3 | q_neighbour_1_pct | -4.1849 | -4.0000 | 4.6225 | 0.1849 | agree within 5 % | n1 scenario A |
| eval21 | L4P3 | q_neighbour_2_pct | -2.4922 | -2.8900 | 13.7647 | 0.3978 | agree within 20 % | n1 scenario A |
| eval21 | L4P3 | q_far_big_pct | 2.2062 | 1.1600 | 90.1939 | 1.0462 | disagree | n1 scenario A |
| eval21 | L4P3 | q_far_all_pct | 2.8466 | 1.4300 | 99.0620 | 1.4166 | disagree | n1 scenario A |
| eval21 | L4P3 | gain_median_big | 0.9709 | 0.9681 | 0.2900 | 0.0028 | agree within 5 % | n1 scenario A |
| eval21 | L4P3 | gain_ls_abs | 0.9416 | 0.9237 | 1.9395 | 0.0179 | agree within 5 % | n1 scenario A |
| eval21 | L4P3 | gain_mean_relative_big | 1.0017 | 0.9905 | 1.1327 | 0.0112 | agree within 5 % | n1 scenario A |
| eval21 | L5P1 | q_on_current_pct | 0.5873 | 0.5000 | 17.4641 | 0.0873 | agree within 20 % | n1 scenario A |
| eval21 | L5P1 | q_neighbour_1_pct | 1.4857 | 1.2200 | 21.7791 | 0.2657 | disagree | n1 scenario A |
| eval21 | L5P1 | q_neighbour_2_pct | 2.0506 | 2.1000 | 2.3520 | 0.0494 | agree within 5 % | n1 scenario A |
| eval21 | L5P1 | q_far_big_pct | 3.4059 | 2.6600 | 28.0417 | 0.7459 | disagree | n1 scenario A |
| eval21 | L5P1 | q_far_all_pct | 3.7043 | 2.8600 | 29.5200 | 0.8443 | disagree | n1 scenario A |
| eval21 | L5P1 | gain_median_big | 1.0150 | 1.0124 | 0.2578 | 0.0026 | agree within 5 % | n1 scenario A |
| eval21 | L5P1 | gain_ls_abs | 1.0124 | 1.0095 | 0.2912 | 0.0029 | agree within 5 % | n1 scenario A |
| eval21 | L5P1 | gain_mean_relative_big | 1.0295 | 1.0219 | 0.7429 | 0.0076 | agree within 5 % | n1 scenario A |
| eval21 | L5P2 | q_on_current_pct | -0.9307 | -0.9500 | 2.0280 | 0.0193 | agree within 5 % | n1 scenario A |
| eval21 | L5P2 | q_neighbour_1_pct | -0.9967 | -1.0200 | 2.2863 | 0.0233 | agree within 5 % | n1 scenario A |
| eval21 | L5P2 | q_neighbour_2_pct | -0.7757 | -0.8500 | 8.7423 | 0.0743 | agree within 20 % | n1 scenario A |
| eval21 | L5P2 | q_far_big_pct | -0.3477 | -0.5500 | 36.7734 | 0.2023 | disagree | n1 scenario A |
| eval21 | L5P2 | q_far_all_pct | -0.4490 | -0.7000 | 35.8607 | 0.2510 | disagree | n1 scenario A |
| eval21 | L5P2 | gain_median_big | 0.9915 | 0.9911 | 0.0442 | 0.0004 | agree within 5 % | n1 scenario A |
| eval21 | L5P2 | gain_ls_abs | 0.9927 | 0.9921 | 0.0578 | 0.0006 | agree within 5 % | n1 scenario A |
| eval21 | L5P2 | gain_mean_relative_big | 0.9942 | 0.9934 | 0.0788 | 0.0008 | agree within 5 % | n1 scenario A |
| eval21 | L5P3 | q_on_current_pct | -3.2584 | -3.3000 | 1.2597 | 0.0416 | agree within 5 % | n1 scenario A |
| eval21 | L5P3 | q_neighbour_1_pct | -3.0647 | -3.3300 | 7.9681 | 0.2653 | agree within 20 % | n1 scenario A |
| eval21 | L5P3 | q_neighbour_2_pct | -2.8969 | -3.5200 | 17.7005 | 0.6231 | agree within 20 % | n1 scenario A |
| eval21 | L5P3 | q_far_big_pct | -1.7291 | -3.2200 | 46.3014 | 1.4909 | disagree | n1 scenario A |
| eval21 | L5P3 | q_far_all_pct | -1.6467 | -3.1100 | 47.0516 | 1.4633 | disagree | n1 scenario A |
| eval21 | L5P3 | gain_median_big | 0.9711 | 0.9667 | 0.4518 | 0.0044 | agree within 5 % | n1 scenario A |
| eval21 | L5P3 | gain_ls_abs | 0.9685 | 0.9672 | 0.1307 | 0.0013 | agree within 5 % | n1 scenario A |
| eval21 | L5P3 | gain_mean_relative_big | 0.9874 | 0.9754 | 1.2251 | 0.0120 | agree within 5 % | n1 scenario A |
| eval21 | L6P1 | q_on_current_pct | -4.6166 | -4.6000 | 0.3610 | 0.0166 | agree within 5 % | n1 scenario A |
| eval21 | L6P1 | q_neighbour_1_pct | -4.5076 | -4.8800 | 7.6303 | 0.3724 | agree within 20 % | n1 scenario A |
| eval21 | L6P1 | q_neighbour_2_pct | -3.7899 | -5.5900 | 32.2023 | 1.8001 | disagree | n1 scenario A |
| eval21 | L6P1 | q_far_big_pct | -1.8257 | -4.1800 | 56.3229 | 2.3543 | disagree | n1 scenario A |
| eval21 | L6P1 | q_far_all_pct | -1.9957 | -4.1500 | 51.9116 | 2.1543 | disagree | n1 scenario A |
| eval21 | L6P1 | gain_median_big | 0.9607 | 0.9532 | 0.7885 | 0.0075 | agree within 5 % | n1 scenario A |
| eval21 | L6P1 | gain_ls_abs | 0.9564 | 0.9543 | 0.2151 | 0.0021 | agree within 5 % | n1 scenario A |
| eval21 | L6P1 | gain_mean_relative_big | 1.0160 | 0.9922 | 2.3975 | 0.0238 | agree within 5 % | n1 scenario A |
| eval21 | L6P2 | q_on_current_pct | -4.0821 | -4.1800 | 2.3415 | 0.0979 | agree within 5 % | n1 scenario A |
| eval21 | L6P2 | q_neighbour_1_pct | -4.1975 | -4.5200 | 7.1347 | 0.3225 | agree within 20 % | n1 scenario A |
| eval21 | L6P2 | q_neighbour_2_pct | -3.1480 | -4.2200 | 25.4024 | 1.0720 | disagree | n1 scenario A |
| eval21 | L6P2 | q_far_big_pct | 0.6675 | -1.8400 | 136.2772 | 2.5075 | disagree | n1 scenario A |
| eval21 | L6P2 | q_far_all_pct | 0.9304 | -1.8900 | 149.2260 | 2.8204 | disagree | n1 scenario A |
| eval21 | L6P2 | gain_median_big | 0.9718 | 0.9633 | 0.8856 | 0.0085 | agree within 5 % | n1 scenario A |
| eval21 | L6P2 | gain_ls_abs | 0.9656 | 0.9616 | 0.4196 | 0.0040 | agree within 5 % | n1 scenario A |
| eval21 | L6P2 | gain_mean_relative_big | 0.9869 | 0.9710 | 1.6352 | 0.0159 | agree within 5 % | n1 scenario A |
| eval21 | L6P3 | q_on_current_pct | -2.7422 | -2.7600 | 0.6460 | 0.0178 | agree within 5 % | n1 scenario A |
| eval21 | L6P3 | q_neighbour_1_pct | -2.3897 | -3.1400 | 23.8964 | 0.7503 | disagree | n1 scenario A |
| eval21 | L6P3 | q_neighbour_2_pct | -1.6594 | -2.7500 | 39.6568 | 1.0906 | disagree | n1 scenario A |
| eval21 | L6P3 | q_far_big_pct | -0.9994 | -2.4800 | 59.7035 | 1.4806 | disagree | n1 scenario A |
| eval21 | L6P3 | q_far_all_pct | -0.7395 | -2.4200 | 69.4431 | 1.6805 | disagree | n1 scenario A |
| eval21 | L6P3 | gain_median_big | 0.9788 | 0.9725 | 0.6493 | 0.0063 | agree within 5 % | n1 scenario A |
| eval21 | L6P3 | gain_ls_abs | 0.9734 | 0.9713 | 0.2115 | 0.0021 | agree within 5 % | n1 scenario A |
| eval21 | L6P3 | gain_mean_relative_big | 0.9804 | 0.9708 | 0.9896 | 0.0096 | agree within 5 % | n1 scenario A |
| eval21 | L7P1 | q_on_current_pct | -7.8046 | -7.9800 | 2.1985 | 0.1754 | agree within 5 % | n1 scenario A |
| eval21 | L7P1 | q_neighbour_1_pct | -7.8075 | -8.5300 | 8.4699 | 0.7225 | agree within 20 % | n1 scenario A |
| eval21 | L7P1 | q_neighbour_2_pct | -6.1727 | -7.8900 | 21.7660 | 1.7173 | disagree | n1 scenario A |
| eval21 | L7P1 | q_far_big_pct | -3.0030 | -5.7800 | 48.0454 | 2.7770 | disagree | n1 scenario A |
| eval21 | L7P1 | q_far_all_pct | -2.6043 | -5.6700 | 54.0695 | 3.0657 | disagree | n1 scenario A |
| eval21 | L7P1 | gain_median_big | 0.9342 | 0.9236 | 1.1444 | 0.0106 | agree within 5 % | n1 scenario A |
| eval21 | L7P1 | gain_ls_abs | 0.9250 | 0.9214 | 0.3861 | 0.0036 | agree within 5 % | n1 scenario A |
| eval21 | L7P1 | gain_mean_relative_big | 0.9494 | 0.9286 | 2.2369 | 0.0208 | agree within 5 % | n1 scenario A |
| eval21 | L7P2 | q_on_current_pct | -3.8566 | -3.9900 | 3.3431 | 0.1334 | agree within 5 % | n1 scenario A |
| eval21 | L7P2 | q_neighbour_1_pct | -3.6901 | -3.9100 | 5.6248 | 0.2199 | agree within 20 % | n1 scenario A |
| eval21 | L7P2 | q_neighbour_2_pct | -3.9230 | -3.7500 | 4.6146 | 0.1730 | agree within 5 % | n1 scenario A |
| eval21 | L7P2 | q_far_big_pct | -1.8849 | -3.4500 | 45.3666 | 1.5651 | disagree | n1 scenario A |
| eval21 | L7P2 | q_far_all_pct | -1.7081 | -3.2700 | 47.7636 | 1.5619 | disagree | n1 scenario A |
| eval21 | L7P2 | gain_median_big | 0.9682 | 0.9625 | 0.5924 | 0.0057 | agree within 5 % | n1 scenario A |
| eval21 | L7P2 | gain_ls_abs | 0.9580 | 0.9552 | 0.2944 | 0.0028 | agree within 5 % | n1 scenario A |
| eval21 | L7P2 | gain_mean_relative_big | 0.9614 | 0.9559 | 0.5802 | 0.0055 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | q_on_current_pct | -3.6067 | -3.6000 | 0.1865 | 0.0067 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | q_neighbour_1_pct | -3.2853 | -3.1900 | 2.9867 | 0.0953 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | q_neighbour_2_pct | -3.2095 | -3.0900 | 3.8662 | 0.1195 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | q_far_big_pct | -3.0375 | -2.6200 | 15.9343 | 0.4175 | agree within 20 % | n1 scenario A |
| eval21 | L7P3 | q_far_all_pct | -3.0330 | -2.7900 | 8.7110 | 0.2430 | agree within 20 % | n1 scenario A |
| eval21 | L7P3 | gain_median_big | 0.9666 | 0.9681 | 0.1557 | 0.0015 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | gain_ls_abs | 0.9667 | 0.9676 | 0.0958 | 0.0009 | agree within 5 % | n1 scenario A |
| eval21 | L7P3 | gain_mean_relative_big | 0.9653 | 0.9683 | 0.3111 | 0.0030 | agree within 5 % | n1 scenario A |
| eval21 | cohort | gain_min | 0.9225 | 0.9218 | 0.0765 | 0.0007 | agree within 5 % | n1 per-case rounded gains |
| eval21 | cohort | gain_max | 1.0150 | 1.0124 | 0.2578 | 0.0026 | agree within 5 % | n1 per-case rounded gains |
| train4 | cohort | gain_min | 0.9225 | 0.9215 | 0.1062 | 0.0010 | agree within 5 % | n1 per-case rounded gains |
| train4 | cohort | gain_max | 1.0020 | 1.0006 | 0.1433 | 0.0014 | agree within 5 % | n1 per-case rounded gains |

Verdict (all matched rows, worst row): **disagree**

eval21 verdict: **disagree**

train4 verdict: **disagree**

## alpha

| cohort | case | metric | project_value | reviewer_value | relative_difference_pct | absolute_difference | verdict | reviewer_source |
|---|---|---|---|---|---|---|---|---|
| train4 | train1 | alpha_saturated | 0.9187 | 0.9800 | 6.2592 | 0.0613 | agree within 20 % | n5 saturated/middle |
| train4 | train1 | R2_saturated | 0.9667 | 0.9650 | 0.1714 | 0.0017 | agree within 5 % | n5 saturated/middle |
| train4 | train1 | a_saturated | 0.9974 | 0.9915 | 0.5981 | 0.0059 | agree within 5 % | n5 saturated/middle |
| train4 | train1 | alpha_middle | 1.1979 | 1.2500 | 4.1648 | 0.0521 | agree within 5 % | n5 saturated/middle |
| train4 | train1 | R2_middle | 0.9654 | 0.9630 | 0.2443 | 0.0024 | agree within 5 % | n5 saturated/middle |
| train4 | train2 | alpha_saturated | 0.8852 | 0.9400 | 5.8305 | 0.0548 | agree within 20 % | n5 saturated/middle |
| train4 | train2 | R2_saturated | 0.9503 | 0.9540 | 0.3870 | 0.0037 | agree within 5 % | n5 saturated/middle |
| train4 | train2 | a_saturated | 1.0154 | 1.0068 | 0.8568 | 0.0086 | agree within 5 % | n5 saturated/middle |
| train4 | train2 | alpha_middle | 1.1331 | 1.1700 | 3.1554 | 0.0369 | agree within 5 % | n5 saturated/middle |
| train4 | train2 | R2_middle | 0.9534 | 0.9540 | 0.0674 | 0.0006 | agree within 5 % | n5 saturated/middle |
| train4 | train3 | alpha_saturated | 0.8401 | 0.8800 | 4.5303 | 0.0399 | agree within 5 % | n5 saturated/middle |
| train4 | train3 | R2_saturated | 0.9353 | 0.9340 | 0.1365 | 0.0013 | agree within 5 % | n5 saturated/middle |
| train4 | train3 | a_saturated | 0.9752 | 0.9737 | 0.1499 | 0.0015 | agree within 5 % | n5 saturated/middle |
| train4 | train3 | alpha_middle | 1.1229 | 1.1600 | 3.1943 | 0.0371 | agree within 5 % | n5 saturated/middle |
| train4 | train3 | R2_middle | 0.9344 | 0.9340 | 0.0408 | 0.0004 | agree within 5 % | n5 saturated/middle |
| train4 | train4 | alpha_saturated | 0.9140 | 0.8900 | 2.6994 | 0.0240 | agree within 5 % | n5 saturated/middle |
| train4 | train4 | R2_saturated | 0.8912 | 0.8970 | 0.6426 | 0.0058 | agree within 5 % | n5 saturated/middle |
| train4 | train4 | a_saturated | 0.9257 | 0.9255 | 0.0234 | 0.0002 | agree within 5 % | n5 saturated/middle |
| train4 | train4 | alpha_middle | 1.3391 | 1.3100 | 2.2186 | 0.0291 | agree within 5 % | n5 saturated/middle |
| train4 | train4 | R2_middle | 0.8966 | 0.9010 | 0.4897 | 0.0044 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P1 | alpha_saturated | 0.9780 | 0.9900 | 1.2096 | 0.0120 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P1 | R2_saturated | 0.9654 | 0.9660 | 0.0606 | 0.0006 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P1 | a_saturated | 0.9886 | 0.9884 | 0.0196 | 0.0002 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P1 | alpha_middle | 1.2211 | 1.2300 | 0.7197 | 0.0089 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P1 | R2_middle | 0.9656 | 0.9660 | 0.0459 | 0.0004 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P2 | alpha_saturated | 0.8521 | 0.8900 | 4.2612 | 0.0379 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P2 | R2_saturated | 0.9604 | 0.9630 | 0.2746 | 0.0026 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P2 | a_saturated | 1.0025 | 1.0018 | 0.0672 | 0.0007 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P2 | alpha_middle | 1.0974 | 1.1300 | 2.8825 | 0.0326 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P2 | R2_middle | 0.9616 | 0.9640 | 0.2497 | 0.0024 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P3 | alpha_saturated | 1.0559 | 1.0700 | 1.3146 | 0.0141 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P3 | R2_saturated | 0.9622 | 0.9590 | 0.3335 | 0.0032 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P3 | a_saturated | 0.9197 | 0.9184 | 0.1463 | 0.0013 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P3 | alpha_middle | 1.5839 | 1.5800 | 0.2466 | 0.0039 | agree within 5 % | n5 saturated/middle |
| eval21 | L1P3 | R2_middle | 0.9601 | 0.9570 | 0.3195 | 0.0031 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P1 | alpha_saturated | 0.8758 | 0.9300 | 5.8303 | 0.0542 | agree within 20 % | n5 saturated/middle |
| eval21 | L2P1 | R2_saturated | 0.9521 | 0.9500 | 0.2209 | 0.0021 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P1 | a_saturated | 0.9944 | 0.9940 | 0.0412 | 0.0004 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P1 | alpha_middle | 1.1948 | 1.2300 | 2.8579 | 0.0352 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P1 | R2_middle | 0.9488 | 0.9470 | 0.1872 | 0.0018 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P2 | alpha_saturated | 1.4385 | 1.2400 | 16.0105 | 0.1985 | agree within 20 % | n5 saturated/middle |
| eval21 | L2P2 | R2_saturated | 0.9614 | 0.9610 | 0.0408 | 0.0004 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P2 | a_saturated | 0.9349 | 0.9335 | 0.1477 | 0.0014 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P2 | alpha_middle | 2.0137 | 1.8500 | 8.8489 | 0.1637 | agree within 20 % | n5 saturated/middle |
| eval21 | L2P2 | R2_middle | 0.9605 | 0.9620 | 0.1589 | 0.0015 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P3 | alpha_saturated | 0.8418 | 0.9000 | 6.4711 | 0.0582 | agree within 20 % | n5 saturated/middle |
| eval21 | L2P3 | R2_saturated | 0.9340 | 0.9330 | 0.1068 | 0.0010 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P3 | a_saturated | 0.9922 | 0.9896 | 0.2586 | 0.0026 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P3 | alpha_middle | 1.1218 | 1.1700 | 4.1210 | 0.0482 | agree within 5 % | n5 saturated/middle |
| eval21 | L2P3 | R2_middle | 0.9347 | 0.9330 | 0.1836 | 0.0017 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P1 | alpha_saturated | 1.0537 | 1.0500 | 0.3511 | 0.0037 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P1 | R2_saturated | 0.9266 | 0.9490 | 2.3590 | 0.0224 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P1 | a_saturated | 0.9506 | 0.9369 | 1.4598 | 0.0137 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P1 | alpha_middle | 1.7992 | 1.7600 | 2.2253 | 0.0392 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P1 | R2_middle | 0.9143 | 0.9280 | 1.4802 | 0.0137 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P2 | alpha_saturated | 0.7725 | 0.7700 | 0.3267 | 0.0025 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P2 | R2_saturated | 0.9339 | 0.9350 | 0.1146 | 0.0011 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P2 | a_saturated | 0.9927 | 0.9936 | 0.0867 | 0.0009 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P2 | alpha_middle | 1.0934 | 1.0800 | 1.2421 | 0.0134 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P2 | R2_middle | 0.9293 | 0.9320 | 0.2882 | 0.0027 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P3 | alpha_saturated | 0.8422 | 0.9100 | 7.4466 | 0.0678 | agree within 20 % | n5 saturated/middle |
| eval21 | L3P3 | R2_saturated | 0.9295 | 0.9300 | 0.0544 | 0.0005 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P3 | a_saturated | 0.9879 | 0.9878 | 0.0083 | 0.0001 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P3 | alpha_middle | 1.3028 | 1.3600 | 4.2090 | 0.0572 | agree within 5 % | n5 saturated/middle |
| eval21 | L3P3 | R2_middle | 0.9232 | 0.9250 | 0.1981 | 0.0018 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P1 | alpha_saturated | 0.9972 | 1.0100 | 1.2711 | 0.0128 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P1 | R2_saturated | 0.9488 | 0.9520 | 0.3341 | 0.0032 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P1 | a_saturated | 0.9891 | 0.9796 | 0.9672 | 0.0095 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P1 | alpha_middle | 1.3856 | 1.3900 | 0.3135 | 0.0044 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P1 | R2_middle | 0.9348 | 0.9390 | 0.4489 | 0.0042 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P2 | alpha_saturated | 1.0428 | 1.0300 | 1.2454 | 0.0128 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P2 | R2_saturated | 0.9540 | 0.9570 | 0.3109 | 0.0030 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P2 | a_saturated | 0.9858 | 0.9796 | 0.6351 | 0.0062 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P2 | alpha_middle | 1.5580 | 1.5100 | 3.1802 | 0.0480 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P2 | R2_middle | 0.9461 | 0.9480 | 0.1954 | 0.0019 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P3 | alpha_saturated | 0.8471 | 0.7900 | 7.2325 | 0.0571 | agree within 20 % | n5 saturated/middle |
| eval21 | L4P3 | R2_saturated | 0.9689 | 0.9650 | 0.4021 | 0.0039 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P3 | a_saturated | 0.9947 | 0.9904 | 0.4333 | 0.0043 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P3 | alpha_middle | 1.2016 | 1.1600 | 3.5888 | 0.0416 | agree within 5 % | n5 saturated/middle |
| eval21 | L4P3 | R2_middle | 0.9650 | 0.9710 | 0.6158 | 0.0060 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P1 | alpha_saturated | 1.0507 | 1.0300 | 2.0107 | 0.0207 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P1 | R2_saturated | 0.9508 | 0.9670 | 1.6775 | 0.0162 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P1 | a_saturated | 1.0249 | 1.0186 | 0.6182 | 0.0063 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P1 | alpha_middle | 1.6092 | 1.5900 | 1.2045 | 0.0192 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P1 | R2_middle | 0.8545 | 0.8910 | 4.0930 | 0.0365 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P2 | alpha_saturated | 1.0468 | 1.0500 | 0.3085 | 0.0032 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P2 | R2_saturated | 0.9654 | 0.9660 | 0.0649 | 0.0006 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P2 | a_saturated | 0.9892 | 0.9884 | 0.0811 | 0.0008 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P2 | alpha_middle | 1.6830 | 1.7000 | 0.9994 | 0.0170 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P2 | R2_middle | 0.9321 | 0.9340 | 0.2068 | 0.0019 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P3 | alpha_saturated | 0.8170 | 0.8900 | 8.1990 | 0.0730 | agree within 20 % | n5 saturated/middle |
| eval21 | L5P3 | R2_saturated | 0.8909 | 0.8880 | 0.3306 | 0.0029 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P3 | a_saturated | 0.9631 | 0.9619 | 0.1207 | 0.0012 | agree within 5 % | n5 saturated/middle |
| eval21 | L5P3 | alpha_middle | 1.2026 | 1.2700 | 5.3098 | 0.0674 | agree within 20 % | n5 saturated/middle |
| eval21 | L5P3 | R2_middle | 0.8910 | 0.8910 | 0.0001 | 0.0000 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P1 | alpha_saturated | 0.8639 | 0.9000 | 4.0161 | 0.0361 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P1 | R2_saturated | 0.8619 | 0.8580 | 0.4499 | 0.0039 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P1 | a_saturated | 0.9421 | 0.9388 | 0.3567 | 0.0033 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P1 | alpha_middle | 1.1991 | 1.2200 | 1.7122 | 0.0209 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P1 | R2_middle | 0.8456 | 0.8480 | 0.2813 | 0.0024 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P2 | alpha_saturated | 1.0513 | 1.0500 | 0.1268 | 0.0013 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P2 | R2_saturated | 0.9610 | 0.9730 | 1.2350 | 0.0120 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P2 | a_saturated | 0.9828 | 0.9664 | 1.6929 | 0.0164 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P2 | alpha_middle | 1.6807 | 1.6600 | 1.2499 | 0.0207 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P2 | R2_middle | 0.9410 | 0.9530 | 1.2604 | 0.0120 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P3 | alpha_saturated | 0.9075 | 0.9200 | 1.3582 | 0.0125 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P3 | R2_saturated | 0.8992 | 0.8980 | 0.1340 | 0.0012 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P3 | a_saturated | 0.9890 | 0.9799 | 0.9243 | 0.0091 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P3 | alpha_middle | 1.5118 | 1.5100 | 0.1191 | 0.0018 | agree within 5 % | n5 saturated/middle |
| eval21 | L6P3 | R2_middle | 0.9030 | 0.9050 | 0.2183 | 0.0020 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P1 | alpha_saturated | 0.9813 | 1.0100 | 2.8464 | 0.0287 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P1 | R2_saturated | 0.9523 | 0.9580 | 0.5998 | 0.0057 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P1 | a_saturated | 0.9451 | 0.9279 | 1.8492 | 0.0172 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P1 | alpha_middle | 1.4960 | 1.5100 | 0.9279 | 0.0140 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P1 | R2_middle | 0.9179 | 0.9300 | 1.3056 | 0.0121 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P2 | alpha_saturated | 0.8519 | 0.8400 | 1.4194 | 0.0119 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P2 | R2_saturated | 0.8605 | 0.8630 | 0.2865 | 0.0025 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P2 | a_saturated | 1.0082 | 1.0049 | 0.3249 | 0.0033 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P2 | alpha_middle | 1.3694 | 1.3400 | 2.1914 | 0.0294 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P2 | R2_middle | 0.8457 | 0.8490 | 0.3849 | 0.0033 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P3 | alpha_saturated | 1.0356 | 1.0600 | 2.3049 | 0.0244 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P3 | R2_saturated | 0.9661 | 0.9650 | 0.1122 | 0.0011 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P3 | a_saturated | 0.9593 | 0.9573 | 0.2101 | 0.0020 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P3 | alpha_middle | 1.4838 | 1.5200 | 2.3841 | 0.0362 | agree within 5 % | n5 saturated/middle |
| eval21 | L7P3 | R2_middle | 0.9500 | 0.9490 | 0.1008 | 0.0010 | agree within 5 % | n5 saturated/middle |

Verdict (all matched rows, worst row): **agree within 20 %**

eval21 verdict: **agree within 20 %**

train4 verdict: **agree within 20 %**

## oed

| cohort | case | metric | project_value | reviewer_value | relative_difference_pct | absolute_difference | verdict | reviewer_source |
|---|---|---|---|---|---|---|---|---|
| protocol | full | full_information | 428.8226 | 423.9000 | 1.1613 | 4.9226 | agree within 5 % | f2 |
| protocol | E1 | OED_D | 30.9360 | 30.6000 | 1.0980 | 0.3360 | agree within 5 % | f2 |
| protocol | E2 | OED_D | 10.5682 | 10.4000 | 1.6170 | 0.1682 | agree within 5 % | f2 |
| protocol | E3 | OED_D | 17.0008 | 16.7000 | 1.8014 | 0.3008 | agree within 5 % | f2 |
| protocol | E4 | OED_D | 8.1124 | 8.1000 | 0.1528 | 0.0124 | agree within 5 % | f2 |
| protocol | E5 | OED_D | 16.5010 | 16.2000 | 1.8579 | 0.3010 | agree within 5 % | f2 |
| protocol | E6 | OED_D | 7.2309 | 7.2000 | 0.4293 | 0.0309 | agree within 5 % | f2 |
| protocol | E7 | OED_D | 15.7512 | 15.4000 | 2.2804 | 0.3512 | agree within 5 % | f2 |
| protocol | E8 | OED_D | 6.1859 | 6.2000 | 0.2273 | 0.0141 | agree within 5 % | f2 |
| protocol | E9 | OED_D | 33.4980 | 33.2000 | 0.8976 | 0.2980 | agree within 5 % | f2 |
| protocol | E10 | OED_D | 6.1457 | 6.1000 | 0.7491 | 0.0457 | agree within 5 % | f2 |
| protocol | E11 | OED_D | 15.7988 | 15.6000 | 1.2746 | 0.1988 | agree within 5 % | f2 |
| protocol | E12 | OED_D | 7.0921 | 7.1000 | 0.1113 | 0.0079 | agree within 5 % | f2 |
| protocol | E13 | OED_D | 16.0589 | 15.8000 | 1.6388 | 0.2589 | agree within 5 % | f2 |
| protocol | E14 | OED_D | 7.0915 | 7.1000 | 0.1197 | 0.0085 | agree within 5 % | f2 |
| protocol | E15 | OED_D | 15.4943 | 15.2000 | 1.9362 | 0.2943 | agree within 5 % | f2 |
| protocol | E16 | OED_D | 6.1740 | 6.2000 | 0.4196 | 0.0260 | agree within 5 % | f2 |
| protocol | E17 | OED_D | 33.3950 | 33.0000 | 1.1970 | 0.3950 | agree within 5 % | f2 |
| protocol | E18 | OED_D | 6.1498 | 6.1000 | 0.8159 | 0.0498 | agree within 5 % | f2 |
| protocol | E19 | OED_D | 15.5475 | 15.3000 | 1.6174 | 0.2475 | agree within 5 % | f2 |
| protocol | E20 | OED_D | 7.0876 | 7.1000 | 0.1753 | 0.0124 | agree within 5 % | f2 |
| protocol | E21 | OED_D | 16.3693 | 16.1000 | 1.6727 | 0.2693 | agree within 5 % | f2 |
| protocol | E22 | OED_D | 7.0873 | 7.0000 | 1.2478 | 0.0873 | agree within 5 % | f2 |
| protocol | E23 | OED_D | 15.5509 | 15.3000 | 1.6397 | 0.2509 | agree within 5 % | f2 |
| protocol | E24 | OED_D | 6.1993 | 6.2000 | 0.0120 | 0.0007 | agree within 5 % | f2 |
| protocol | E25 | OED_D | 33.2785 | 32.9000 | 1.1505 | 0.3785 | agree within 5 % | f2 |
| protocol | E26 | OED_D | 6.1479 | 6.1000 | 0.7855 | 0.0479 | agree within 5 % | f2 |
| protocol | E27 | OED_D | 16.0090 | 15.7000 | 1.9683 | 0.3090 | agree within 5 % | f2 |
| protocol | E28 | OED_D | 7.2036 | 7.2000 | 0.0496 | 0.0036 | agree within 5 % | f2 |
| protocol | E29 | OED_D | 16.6323 | 16.3000 | 2.0386 | 0.3323 | agree within 5 % | f2 |
| protocol | E30 | OED_D | 7.6734 | 7.6000 | 0.9654 | 0.0734 | agree within 5 % | f2 |
| protocol | E31 | OED_D | 17.6150 | 17.3000 | 1.8207 | 0.3150 | agree within 5 % | f2 |
| protocol | E32 | OED_D | 3.8773 | 3.8000 | 2.0351 | 0.0773 | agree within 5 % | f2 |
| protocol | E1_E2 | OED_D | 35.1139 | 34.8000 | 0.9020 | 0.3139 | agree within 5 % | f2 |
| protocol | E2_E3 | OED_D | 25.2976 | 24.9000 | 1.5966 | 0.3976 | agree within 5 % | f2 |
| protocol | E3_E4 | OED_D | 22.2772 | 22.0000 | 1.2601 | 0.2772 | agree within 5 % | f2 |
| protocol | E4_E5 | OED_D | 22.3814 | 22.1000 | 1.2735 | 0.2814 | agree within 5 % | f2 |
| protocol | E5_E6 | OED_D | 21.4449 | 21.1000 | 1.6345 | 0.3449 | agree within 5 % | f2 |
| protocol | E6_E7 | OED_D | 20.5332 | 20.2000 | 1.6494 | 0.3332 | agree within 5 % | f2 |
| protocol | E7_E8 | OED_D | 19.6954 | 19.4000 | 1.5225 | 0.2954 | agree within 5 % | f2 |
| protocol | E8_E9 | OED_D | 37.7498 | 37.4000 | 0.9352 | 0.3498 | agree within 5 % | f2 |
| protocol | E9_E10 | OED_D | 37.7049 | 37.4000 | 0.8153 | 0.3049 | agree within 5 % | f2 |
| protocol | E10_E11 | OED_D | 19.7175 | 19.5000 | 1.1154 | 0.2175 | agree within 5 % | f2 |
| protocol | E11_E12 | OED_D | 20.5812 | 20.3000 | 1.3851 | 0.2812 | agree within 5 % | f2 |
| protocol | E12_E13 | OED_D | 20.9053 | 20.6000 | 1.4821 | 0.3053 | agree within 5 % | f2 |
| protocol | E13_E14 | OED_D | 20.9318 | 20.6000 | 1.6108 | 0.3318 | agree within 5 % | f2 |
| protocol | E14_E15 | OED_D | 20.1588 | 19.9000 | 1.3005 | 0.2588 | agree within 5 % | f2 |
| protocol | E15_E16 | OED_D | 19.4298 | 19.1000 | 1.7266 | 0.3298 | agree within 5 % | f2 |
| protocol | E16_E17 | OED_D | 37.6323 | 37.3000 | 0.8910 | 0.3323 | agree within 5 % | f2 |
| protocol | E17_E18 | OED_D | 37.6121 | 37.2000 | 1.1078 | 0.4121 | agree within 5 % | f2 |
| protocol | E18_E19 | OED_D | 19.4795 | 19.2000 | 1.4555 | 0.2795 | agree within 5 % | f2 |
| protocol | E19_E20 | OED_D | 20.2012 | 19.9000 | 1.5137 | 0.3012 | agree within 5 % | f2 |
| protocol | E20_E21 | OED_D | 21.2264 | 20.9000 | 1.5619 | 0.3264 | agree within 5 % | f2 |
| protocol | E21_E22 | OED_D | 21.1956 | 20.9000 | 1.4145 | 0.2956 | agree within 5 % | f2 |
| protocol | E22_E23 | OED_D | 20.2311 | 19.9000 | 1.6640 | 0.3311 | agree within 5 % | f2 |
| protocol | E23_E24 | OED_D | 19.4953 | 19.2000 | 1.5382 | 0.2953 | agree within 5 % | f2 |
| protocol | E24_E25 | OED_D | 37.5431 | 37.2000 | 0.9222 | 0.3431 | agree within 5 % | f2 |
| protocol | E25_E26 | OED_D | 37.5224 | 37.1000 | 1.1385 | 0.4224 | agree within 5 % | f2 |
| protocol | E26_E27 | OED_D | 19.9758 | 19.7000 | 1.3998 | 0.2758 | agree within 5 % | f2 |
| protocol | E27_E28 | OED_D | 20.7017 | 20.4000 | 1.4790 | 0.3017 | agree within 5 % | f2 |
| protocol | E28_E29 | OED_D | 21.6737 | 21.4000 | 1.2791 | 0.2737 | agree within 5 % | f2 |
| protocol | E29_E30 | OED_D | 22.2271 | 21.9000 | 1.4935 | 0.3271 | agree within 5 % | f2 |
| protocol | E30_E31 | OED_D | 23.0440 | 22.8000 | 1.0700 | 0.2440 | agree within 5 % | f2 |
| protocol | E31_E32 | OED_D | 17.6150 | 17.3000 | 1.8207 | 0.3150 | agree within 5 % | f2 |
| protocol | E32_E1 | OED_D | 35.2217 | 34.9000 | 0.9218 | 0.3217 | agree within 5 % | f2 |
| protocol | L1 | OED_D | 0.0000 | 0.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L1 | N_valid | 2356.0000 | 2356.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L2 | OED_D | 35.1139 | 34.8000 | 0.9020 | 0.3139 | agree within 5 % | f2 |
| protocol | L2 | N_valid | 1624.0000 | 1624.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L3 | OED_D | 56.9296 | 56.4000 | 0.9390 | 0.5296 | agree within 5 % | f2 |
| protocol | L3 | N_valid | 1404.0000 | 1404.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L4 | OED_D | 81.3585 | 80.5000 | 1.0665 | 0.8585 | agree within 5 % | f2 |
| protocol | L4 | N_valid | 1200.0000 | 1200.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L5 | OED_D | 105.4158 | 104.3000 | 1.0698 | 1.1158 | agree within 5 % | f2 |
| protocol | L5 | N_valid | 1012.0000 | 1012.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L6 | OED_D | 151.6034 | 150.2000 | 0.9343 | 1.4034 | agree within 5 % | f2 |
| protocol | L6 | N_valid | 630.0000 | 630.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | L7 | OED_D | 178.2762 | 176.6000 | 0.9492 | 1.6762 | agree within 5 % | f2 |
| protocol | L7 | N_valid | 513.0000 | 513.0000 | 0.0000 | 0.0000 | agree within 5 % | f2 |
| protocol | sinks | min | 30.9360 | 30.6000 | 1.0980 | 0.3360 | agree within 5 % | f2 per-electrode rounded values |
| protocol | sinks | max | 33.4980 | 33.2000 | 0.8976 | 0.2980 | agree within 5 % | f2 per-electrode rounded values |
| protocol | sinks | median | 33.3368 | 32.9500 | 1.1738 | 0.3868 | agree within 5 % | f2 per-electrode rounded values |
| protocol | other_injecting | min | 15.4943 | 15.2000 | 1.9362 | 0.2943 | agree within 5 % | f2 per-electrode rounded values |
| protocol | other_injecting | max | 17.6150 | 17.3000 | 1.8207 | 0.3150 | agree within 5 % | f2 per-electrode rounded values |
| protocol | other_injecting | median | 16.0340 | 15.7500 | 1.8030 | 0.2840 | agree within 5 % | f2 per-electrode rounded values |
| protocol | measuring_only | min | 3.8773 | 3.8000 | 2.0351 | 0.0773 | agree within 5 % | f2 per-electrode rounded values |
| protocol | measuring_only | max | 10.5682 | 10.4000 | 1.6170 | 0.1682 | agree within 5 % | f2 per-electrode rounded values |
| protocol | measuring_only | median | 7.0875 | 7.0500 | 0.5312 | 0.0375 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_with_sink | min | 35.1139 | 34.8000 | 0.9020 | 0.3139 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_with_sink | max | 37.7498 | 37.4000 | 0.9352 | 0.3498 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_with_sink | median | 37.5776 | 37.2000 | 1.0150 | 0.3776 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_without_sink | min | 17.6150 | 17.3000 | 1.8207 | 0.3150 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_without_sink | max | 25.2976 | 24.9000 | 1.5966 | 0.3976 | agree within 5 % | f2 per-electrode rounded values |
| protocol | pairs_without_sink | median | 20.6414 | 20.3500 | 1.4322 | 0.2914 | agree within 5 % | f2 per-electrode rounded values |

Verdict (all matched rows, worst row): **agree within 5 %**

## margin_bootstrap

| cohort | case | metric | project_value | reviewer_value | relative_difference_pct | absolute_difference | verdict | reviewer_source |
|---|---|---|---|---|---|---|---|---|
| eval21 | classical | comparator_mean | 0.4910 | 0.4894 | 0.3333 | 0.0016 | agree within 5 % | n9 |
| eval21 | classical | background_mean | 0.3189 | 0.3189 | 0.0064 | 0.0000 | agree within 5 % | n9 |
| eval21 | classical | difference_mean | 0.1721 | 0.1705 | 0.9446 | 0.0016 | agree within 5 % | n9 |
| eval21 | classical | difference_sd | 0.2362 | 0.2347 | 0.6519 | 0.0015 | agree within 5 % | n9 |
| eval21 | classical | percentile_lo | 0.0704 | 0.0690 | 2.0259 | 0.0014 | agree within 5 % | n9 |
| eval21 | classical | percentile_hi | 0.2670 | 0.2650 | 0.7625 | 0.0020 | agree within 5 % | n9 |
| eval21 | classical | bca_lo | 0.0624 | 0.0610 | 2.2298 | 0.0014 | agree within 5 % | n9 |
| eval21 | classical | bca_hi | 0.2611 | 0.2590 | 0.8297 | 0.0021 | agree within 5 % | n9 |
| eval21 | classical | t_lo | 0.0646 | 0.0640 | 0.9060 | 0.0006 | agree within 5 % | n9 |
| eval21 | classical | t_hi | 0.2796 | 0.2770 | 0.9535 | 0.0026 | agree within 5 % | n9 |
| eval21 | classical | stratified_lo | 0.0990 | 0.0980 | 1.0578 | 0.0010 | agree within 5 % | n9 |
| eval21 | classical | stratified_hi | 0.2431 | 0.2410 | 0.8747 | 0.0021 | agree within 5 % | n9 |
| eval21 | classical | margin_over_mean_pct | 29.0511 | 29.3000 | 0.8495 | 0.2489 | agree within 5 % | n9 |
| eval21 | classical | between_level_share | 0.5886 | 0.5890 | 0.0726 | 0.0004 | agree within 5 % | n9 |
| eval21 | classical | comparator_width_unstratified | 0.2361 | 0.2360 | 0.0438 | 0.0001 | agree within 5 % | n9 |
| eval21 | classical | comparator_width_stratified | 0.1501 | 0.1500 | 0.0403 | 0.0001 | agree within 5 % | n9 |
| eval21 | classical | comparator_width_reduction_pct | 36.4429 | 36.5000 | 0.1564 | 0.0571 | agree within 5 % | n9 |
| eval21 | classical | margin_over_lower_percentile_pct | 71.0249 | 72.0000 | 1.3543 | 0.9751 | agree within 5 % | n9 |
| eval21 | classical | half_lower_percentile | 0.0352 | 0.0350 | 0.5683 | 0.0002 | agree within 5 % | n9 |
| eval21 | classical | margin_over_lower_bca_pct | 80.1794 | 81.6000 | 1.7410 | 1.4206 | agree within 5 % | n9 |
| eval21 | classical | half_lower_bca | 0.0312 | 0.0310 | 0.5809 | 0.0002 | agree within 5 % | n9 |
| eval21 | classical | margin_over_lower_stratified_pct | 50.4864 | 51.1000 | 1.2008 | 0.6136 | agree within 5 % | n9 |
| eval21 | classical | half_lower_stratified | 0.0495 | 0.0490 | 1.0578 | 0.0005 | agree within 5 % | n9 |
| supplemental | S-CA | comparator_mean | 0.5572 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | background_mean | 0.3189 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | difference_mean | 0.2382 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | difference_sd | 0.2712 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | percentile_lo | 0.1217 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | percentile_hi | 0.3478 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | bca_lo | 0.1142 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | bca_hi | 0.3417 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | t_lo | 0.1148 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | t_hi | 0.3617 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | stratified_lo | 0.1467 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | stratified_hi | 0.3241 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | margin_over_mean_pct | 20.9865 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | between_level_share | 0.4941 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | comparator_width_unstratified | 0.2190 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | comparator_width_stratified | 0.1559 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | comparator_width_reduction_pct | 28.8124 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | margin_over_lower_percentile_pct | 41.0990 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | half_lower_percentile | 0.0608 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | margin_over_lower_bca_pct | 43.7838 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | half_lower_bca | 0.0571 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | margin_over_lower_stratified_pct | 34.0898 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | S-CA | half_lower_stratified | 0.0733 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | comparator_mean | 0.4909 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | background_mean | 0.3189 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | difference_mean | 0.1720 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | difference_sd | 0.2362 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | percentile_lo | 0.0703 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | percentile_hi | 0.2669 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | bca_lo | 0.0623 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | bca_hi | 0.2611 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | t_lo | 0.0645 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | t_hi | 0.2796 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | stratified_lo | 0.0989 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | stratified_hi | 0.2431 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | margin_over_mean_pct | 29.0669 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | between_level_share | 0.5886 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | comparator_width_unstratified | 0.2361 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | comparator_width_stratified | 0.1501 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | comparator_width_reduction_pct | 36.4335 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | margin_over_lower_percentile_pct | 71.1172 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | half_lower_percentile | 0.0352 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | margin_over_lower_bca_pct | 80.2292 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | half_lower_bca | 0.0312 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | margin_over_lower_stratified_pct | 50.5636 | N/A | N/A | N/A | not applicable | none: supplemental comparator |
| supplemental | REV-C_classical | half_lower_stratified | 0.0494 | N/A | N/A | N/A | not applicable | none: supplemental comparator |

Verdict (all matched rows, worst row): **agree within 5 %**

## Ranking audit

| metric | non_tied_reviewer_pairs | pairwise_order_agreement | kendall_tau | order_status |
|---|---|---|---|---|
| q_eval21_gain_ls_abs | 210.0000 | 0.9762 | 0.9524 | disagree |
| q_eval21_gain_mean_relative_big | 209.0000 | 0.9426 | 0.8831 | disagree |
| q_eval21_gain_median_big | 209.0000 | 0.9522 | 0.9022 | disagree |
| q_eval21_q_far_all_pct | 210.0000 | 0.9190 | 0.8381 | disagree |
| q_eval21_q_far_big_pct | 210.0000 | 0.9190 | 0.8381 | disagree |
| q_eval21_q_neighbour_1_pct | 210.0000 | 0.9810 | 0.9619 | disagree |
| q_eval21_q_neighbour_2_pct | 210.0000 | 0.9619 | 0.9238 | disagree |
| q_eval21_q_on_current_pct | 210.0000 | 0.9952 | 0.9905 | disagree |
| q_class_order_L1P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L1P2 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L1P3 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L2P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L2P2 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L2P3 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L3P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L3P2 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L3P3 | 6.0000 | 0.5000 | 0.0000 | disagree |
| q_class_order_L4P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L4P2 | 3.0000 | 0.6667 | 0.2357 | disagree |
| q_class_order_L4P3 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L5P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L5P2 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L5P3 | 6.0000 | 0.5000 | 0.0000 | disagree |
| q_class_order_L6P1 | 6.0000 | 0.5000 | 0.0000 | disagree |
| q_class_order_L6P2 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L6P3 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_L7P1 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_L7P2 | 6.0000 | 0.6667 | 0.3333 | disagree |
| q_class_order_L7P3 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_gain_ls_abs | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_gain_mean_relative_big | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_gain_median_big | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_q_far_all_pct | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_q_far_big_pct | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_q_neighbour_1_pct | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_q_neighbour_2_pct | 6.0000 | 1.0000 | 1.0000 | agree |
| q_train4_q_on_current_pct | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_train1 | 6.0000 | 0.6667 | 0.3333 | disagree |
| q_class_order_train2 | 6.0000 | 1.0000 | 1.0000 | agree |
| q_class_order_train3 | 6.0000 | 0.8333 | 0.6667 | disagree |
| q_class_order_train4 | 6.0000 | 1.0000 | 1.0000 | agree |
| alpha_eval21_R2_middle | 209.0000 | 0.9617 | 0.9212 | disagree |
| alpha_eval21_R2_saturated | 208.0000 | 0.8558 | 0.7081 | disagree |
| alpha_eval21_a_saturated | 208.0000 | 0.9519 | 0.8995 | disagree |
| alpha_eval21_alpha_middle | 206.0000 | 0.9563 | 0.9039 | disagree |
| alpha_eval21_alpha_saturated | 203.0000 | 0.9212 | 0.8282 | disagree |
| alpha_train4_R2_middle | 6.0000 | 1.0000 | 1.0000 | agree |
| alpha_train4_R2_saturated | 6.0000 | 1.0000 | 1.0000 | agree |
| alpha_train4_a_saturated | 6.0000 | 1.0000 | 1.0000 | agree |
| alpha_train4_alpha_middle | 6.0000 | 1.0000 | 1.0000 | agree |
| alpha_train4_alpha_saturated | 6.0000 | 0.8333 | 0.6667 | disagree |
| OED_single | 485.0000 | 1.0000 | 0.9888 | agree |
| OED_pair | 488.0000 | 1.0000 | 0.9919 | agree |
| OED_challenge | 21.0000 | 1.0000 | 1.0000 | agree |
| OED_role_median | 3.0000 | 1.0000 | 1.0000 | agree |

## Additional diagnostics

| case | cohort | local_reference_max_abs_delta | class_assignment_difference_count | cyclic_q_on_current_pct | cyclic_q_neighbour_1_pct | cyclic_q_neighbour_2_pct | cyclic_q_far_big_pct | cyclic_q_far_all_pct | cyclic_gain_median_big | cyclic_gain_ls_abs | cyclic_gain_mean_relative_big |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train1 | train4 | 0.0000 | 39.0000 | -0.7529 | -0.6530 | -0.7474 | 0.2577 | 0.4415 | 0.9938 | 0.9910 | 1.0066 |
| train2 | train4 | 0.0000 | 39.0000 | -0.0354 | 0.1259 | 0.4155 | 1.0373 | 1.1198 | 1.0020 | 1.0015 | 1.0203 |
| train3 | train4 | 0.0000 | 39.0000 | -2.2661 | -2.3840 | -1.9649 | 0.0708 | -0.0374 | 0.9803 | 0.9791 | 1.0150 |
| train4 | train4 | 0.0000 | 39.0000 | -7.7840 | -8.0804 | -7.8870 | -7.3305 | -7.3838 | 0.9225 | 0.9220 | 0.9202 |
| L1P1 | eval21 | 0.0000 | 39.0000 | -1.0437 | -1.2124 | -1.3126 | -1.1966 | -1.2486 | 0.9885 | 0.9890 | 0.9866 |
| L1P2 | eval21 | 0.0000 | 39.0000 | 0.2617 | 0.3803 | 0.4298 | 1.6219 | 1.3257 | 1.0055 | 1.0063 | 1.0431 |
| L1P3 | eval21 | 0.0000 | 39.0000 | -7.6929 | -7.9835 | -7.9933 | -7.5121 | -7.7483 | 0.9225 | 0.9241 | 0.9238 |
| L2P1 | eval21 | 0.0000 | 39.0000 | -0.4766 | -0.3555 | -0.1710 | 0.9922 | 0.9658 | 0.9978 | 0.9962 | 1.0136 |
| L2P2 | eval21 | 0.0000 | 39.0000 | -6.5197 | -6.5848 | -6.4190 | -4.8768 | -5.4322 | 0.9380 | 0.9413 | 0.9519 |
| L2P3 | eval21 | 0.0000 | 39.0000 | -0.7532 | -0.5858 | 0.2944 | 3.5357 | 3.3724 | 1.0016 | 0.9956 | 1.0385 |
| L3P1 | eval21 | 0.0000 | 39.0000 | -6.3028 | -5.8790 | -5.3876 | -3.2324 | -3.7406 | 0.9451 | 0.9468 | 0.9558 |
| L3P2 | eval21 | 0.0000 | 39.0000 | -1.4472 | -1.5661 | -2.4264 | -6.8236 | -6.8783 | 0.9738 | 0.9742 | 0.9571 |
| L3P3 | eval21 | 0.0000 | 39.0000 | -1.1300 | -1.1323 | -1.0872 | -0.7539 | -0.7638 | 0.9894 | 0.9890 | 0.9931 |
| L4P1 | eval21 | 0.0000 | 39.0000 | -2.0073 | -1.6373 | -1.2212 | -0.2982 | -0.6839 | 0.9850 | 0.9811 | 0.9910 |
| L4P2 | eval21 | 0.0000 | 39.0000 | -1.8308 | -1.7840 | -1.5025 | -0.8125 | -0.8393 | 0.9846 | 0.9838 | 0.9873 |
| L4P3 | eval21 | 0.0000 | 39.0000 | -4.0846 | -4.1863 | -2.4922 | 2.7632 | 3.4976 | 0.9709 | 0.9416 | 1.0017 |
| L5P1 | eval21 | 0.0000 | 39.0000 | 0.5873 | 1.3228 | 2.4317 | 3.4792 | 3.8350 | 1.0150 | 1.0124 | 1.0295 |
| L5P2 | eval21 | 0.0000 | 39.0000 | -0.9307 | -0.9936 | -0.9022 | -0.2064 | -0.3699 | 0.9915 | 0.9927 | 0.9942 |
| L5P3 | eval21 | 0.0000 | 39.0000 | -3.2584 | -3.0815 | -2.8770 | -1.6591 | -1.6010 | 0.9711 | 0.9685 | 0.9874 |
| L6P1 | eval21 | 0.0000 | 39.0000 | -4.6166 | -4.5583 | -3.6717 | -1.8394 | -2.0072 | 0.9607 | 0.9564 | 1.0160 |
| L6P2 | eval21 | 0.0000 | 39.0000 | -4.0821 | -4.0657 | -3.4947 | 1.1166 | 1.1539 | 0.9718 | 0.9656 | 0.9869 |
| L6P3 | eval21 | 0.0000 | 39.0000 | -2.7422 | -2.4148 | -1.9260 | -0.8815 | -0.6205 | 0.9788 | 0.9734 | 0.9804 |
| L7P1 | eval21 | 0.0000 | 39.0000 | -7.8046 | -7.6704 | -6.2942 | -2.8052 | -2.4994 | 0.9342 | 0.9250 | 0.9494 |
| L7P2 | eval21 | 0.0000 | 39.0000 | -3.8566 | -3.6265 | -4.1049 | -1.8608 | -1.6933 | 0.9682 | 0.9580 | 0.9614 |
| L7P3 | eval21 | 0.0000 | 39.0000 | -3.6067 | -3.2526 | -3.4862 | -3.0213 | -3.0176 | 0.9666 | 0.9667 | 0.9653 |

## Bootstrap inputs

| level | phantom | classical | S_CA | REV_C_classical | REV_C_minus_G4P | all_background |
|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | 0.9221 | 0.9699 | 0.9221 | 0.0000 | 0.5019 |
| 1.0000 | 2.0000 | 0.8739 | 0.9580 | 0.8739 | 0.0000 | 0.5006 |
| 1.0000 | 3.0000 | 0.7548 | 0.3592 | 0.7548 | 0.0000 | 0.5075 |
| 2.0000 | 1.0000 | 0.7668 | 0.9125 | 0.7668 | 0.0000 | 0.5010 |
| 2.0000 | 2.0000 | 0.6342 | 0.6970 | 0.6342 | 0.0001 | 0.5425 |
| 2.0000 | 3.0000 | 0.7465 | 0.9333 | 0.7464 | -0.0001 | 0.5001 |
| 3.0000 | 1.0000 | 0.1466 | 0.2276 | 0.1466 | -0.0001 | 0.5002 |
| 3.0000 | 2.0000 | 0.8738 | 0.5442 | 0.8739 | 0.0000 | 0.5000 |
| 3.0000 | 3.0000 | 0.5302 | 0.8325 | 0.5301 | -0.0001 | 0.5113 |
| 4.0000 | 1.0000 | 0.5379 | 0.6271 | 0.5381 | 0.0002 | 0.0064 |
| 4.0000 | 2.0000 | 0.3443 | 0.4235 | 0.3440 | -0.0003 | 0.0586 |
| 4.0000 | 3.0000 | 0.5280 | 0.7038 | 0.5277 | -0.0003 | 0.0196 |
| 5.0000 | 1.0000 | 0.2847 | 0.3715 | 0.2849 | 0.0002 | 0.0019 |
| 5.0000 | 2.0000 | 0.6166 | 0.2661 | 0.6162 | -0.0004 | 0.5051 |
| 5.0000 | 3.0000 | 0.2324 | 0.7077 | 0.2327 | 0.0003 | 0.5003 |
| 6.0000 | 1.0000 | 0.2802 | 0.6702 | 0.2798 | -0.0005 | 0.5000 |
| 6.0000 | 2.0000 | 0.1812 | 0.3788 | 0.1832 | 0.0020 | 0.0082 |
| 6.0000 | 3.0000 | 0.1218 | 0.2614 | 0.1225 | 0.0007 | 0.0252 |
| 7.0000 | 1.0000 | 0.0294 | 0.3134 | 0.0286 | -0.0007 | 0.0035 |
| 7.0000 | 2.0000 | 0.2031 | 0.2583 | 0.2006 | -0.0026 | 0.0035 |
| 7.0000 | 3.0000 | 0.7029 | 0.2847 | 0.7023 | -0.0006 | 0.5000 |


# REV3-A3c matched-linearization K/R OED_D comparison

Prior is SMPrior at sigma=1.000 S/m for both settings. Jacobian sigma values are 0.745 and 1.000 S/m. No frozen values were modified.

| Metric | S0745 K | S0745 R | S1000 K | S1000 R |
| --- | --- | --- | --- | --- |
| Total information | 507.486320 | 508.452401 | 428.822648 | 429.578914 |
| Injection minimum | 6 | 9 | 6 | 9 |
| Injection maximum | 20 | 10 | 20 | 10 |
| injecting_single OED_D minimum | 17.883791 | 20.160748 | 15.494307 | 17.659838 |
| injecting_single OED_D maximum | 37.482261 | 23.666361 | 33.498018 | 20.830802 |
| injecting_single worst loss (%) | 7.385866 | 4.654587 | 7.811625 | 4.849121 |
| injecting_sink OED_D minimum | 34.628671 | 20.160748 | 30.935998 | 17.659838 |
| injecting_sink OED_D maximum | 37.482261 | 23.475642 | 33.498018 | 20.628257 |
| injecting_sink worst loss (%) | 7.385866 | 4.617078 | 7.811625 | 4.801972 |
| injecting_other OED_D minimum | 17.883791 | 21.702556 | 15.494307 | 19.002995 |
| injecting_other OED_D maximum | 20.383749 | 23.666361 | 17.614987 | 20.830802 |
| injecting_other worst loss (%) | 4.016611 | 4.654587 | 4.107756 | 4.849121 |
| measuring_single OED_D minimum | 4.479288 | 4.229502 | 3.877334 | 3.680120 |
| measuring_single OED_D maximum | 11.863305 | 11.642320 | 10.568171 | 10.296856 |
| measuring_single worst loss (%) | 2.337660 | 2.289756 | 2.464462 | 2.396965 |
| adjacent_pair OED_D minimum | 20.383749 | 23.484667 | 17.614987 | 20.536643 |
| adjacent_pair OED_D maximum | 42.336098 | 32.081152 | 37.749758 | 28.304589 |
| adjacent_pair worst loss (%) | 8.342313 | 6.309568 | 8.803117 | 6.588915 |

## R/K worst-case ratios

| Setting | Failure type | R/K max OED_D | R/K worst % |
| --- | --- | --- | --- |
| S0745 | injecting_single | 0.631402 | 0.630202 |
| S0745 | injecting_sink | 0.626313 | 0.625123 |
| S0745 | injecting_other | 1.161041 | 1.158835 |
| S0745 | measuring_single | 0.981372 | 0.979508 |
| S0745 | adjacent_pair | 0.757773 | 0.756333 |
| S1000 | injecting_single | 0.621852 | 0.620757 |
| S1000 | injecting_sink | 0.615805 | 0.614721 |
| S1000 | injecting_other | 1.182561 | 1.180479 |
| S1000 | measuring_single | 0.974327 | 0.972612 |
| S1000 | adjacent_pair | 0.749795 | 0.748475 |

## Frozen-reference acceptance

| Reference | Maximum relative difference | Tolerance |
| --- | --- | --- |
| REV1_E10_single | 0.000018 | 0.000100 |
| REV1_E10_pair | 0.000020 | 0.000100 |
| A3_protocol_K | 0.000000 | 0.000010 |

Historical S04 full/prior logdet differences and A3 E32 frozen numerical drift remain an open cross-machine tolerance issue and are not re-investigated in this run.

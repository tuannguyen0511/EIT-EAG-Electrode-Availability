# Data for the MATLAB redraw (W10 Figs. 2-7)
On PC2 this folder is `C:/Users/tuan/EIT/Deeplearning/EIT_EAG/04_runs/EAG_W10_matlab_data/`. Read only.

| File | Columns / variables |
|---|---|
| fig2_levels.csv | model (S-CA augmented network, S-T channel exclusion, S-B no augmentation, classical), level, mean, seed_min, seed_max, P1-P3 (phantom scores) |
| fig3a_residuals.csv | phantom, residual_on_current, residual_first_neighbour, residual_second_neighbour, residual_far (fractions; plot ×100) |
| fig3b_contrasts.csv | row (label), left, right, scope (level/mask), mean, lo, hi |
| fig4_masks_by_k.csv | model (S-CA augmented, GA gain perturbation, S-B no augmentation, classical, LC level-conditioned, IMP Gaussian imputation), families (seen/unseen), k, mean, lo, hi |
| fig5_sim_vs_measured.csv | mask_id, family, k, N_valid, sim, real, sim_c, real_c (plot rows with N_valid > 0 only: 167 masks) |
| fig6_gallery.mat | images 4x6x256x256 int8 (0 background, 1 resistive, 2 conductive; row 1 of each image = top), lost_electrodes 6x32 (columns; electrode 1 at the top, counterclockwise), ktc_score 3x6 (reconstruction rows), rows, columns |
| fig6_gallery_scores.csv | same scores in long form |
| fig7abc_tank.mat | px_cm 3144x2 pixel centers (cm, y up, 0.25 cm grid, radius 8 cm), values 3x3x3144 (row x column x pixel), vmax_per_row 1x3, objects_xy_cm_isacrylic 3x2x3, estimated_centers_cm 3x3x2x2 (row, column, object, xy), lost_electrodes 3x16 (per column; electrode e, 0-based, at angle pi/2 - 2*pi*e/16), notes |
| fig7d_distance.csv | bin (0 = 0-1 steps ... 5 = >=5), mean_mm, lo95, hi95, n, k, method (one-step / network). KIT4 and Deng curves (k = 3): see below |
| current_*.png | current matplotlib figures, reference only |

KIT4 and Deng curves of Fig. 7d are not in fig7d_distance.csv; their values are in `kit4_deng_distance.csv` (columns run, bin_lower_step, mean_mm, lo95, hi95, k).

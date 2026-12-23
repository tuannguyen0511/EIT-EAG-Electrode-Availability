# W18 numbers: plan (written 2026-12-23; exploratory, answers the final mock review)
Trial values were seen before this plan (07_paper/REVIEW/FINAL_ROUND). No training, no new measurement. Margin 0.05 unchanged.
1. Budget of D: phantom sampling = within-level standard error with divisor n-1 (three phantoms per level, seven levels), 14 degrees of freedom. The other components are those of EAG_W16_numbers.
2. Budget of the location effect E in tank A (three adjacent lost electrodes, mean added error near minus distant, mm):
   - position sampling: bootstrap over the 20 distinct cylinder coordinates (|x|, y), 10 000 draws, times sqrt(20/19), 19 degrees of freedom;
   - channel reference (plain average over other arrangements), segmentation threshold (70 %) and frequency band (20-40 kHz): rectangular, half-width = |change|;
   - cylinder position: rectangular, half-width = largest |change| when all assumed centres move by 1 mm (radially in x, or up/down). 1 mm is an assumed tolerance; it was not measured;
   - repeatability cannot be evaluated (one recording per arrangement).
3. Rank correlation within n_L between descriptors and measured mask means (main network, linearized), masks with 1+ lost electrode and 1+ valid channel.
4. Added error against centre-to-electrode distance / tank diameter for one and three lost electrodes, tank A, bootstrap over arrangements.
5. Paired differences per phantom (median, number of phantoms) for D and for on-current perturbation minus no perturbation.
6. E-01: channel difference divided by the object signal, primary pairs.

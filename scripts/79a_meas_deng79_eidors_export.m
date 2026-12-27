% Matrices of the one-step reconstruction in 21b_x2_classical.m for script 79 (GNU Octave 8.4 or MATLAB, EIDORS 3.12).
% Environment: EIDORS_STARTUP = path of eidors_startup.m, EIDORS_MAT = output file.
more off; warning('off','all'); run(getenv('EIDORS_STARTUP'));
invm=mk_common_model('j2c2',16);
invm.fwd_model.electrode=invm.fwd_model.electrode(1:16); invm.fwd_model.nodes=invm.fwd_model.nodes*10.5;
invm.fwd_model.stimulation=mk_stim_patterns(16,1,'{ad}','{ad}',{'no_meas_current','no_rotate_meas'},20);
invm.reconst_type='difference'; invm.RtR_prior=@prior_gaussian_HPF; invm.solve=@inv_solve_diff_GN_one_step;
tic; J=calc_jacobian(calc_jacobian_bkgnd(invm)); toc, tic; RtR=calc_RtR_prior(invm); toc
W=calc_meas_icov(invm); hp=calc_hyperparameter(invm);
im=mk_image(invm.fwd_model,1); im.elem_data=(1:6400)'; im.calc_colours.npoints=64; ix=squeeze(calc_slices(im));
W=full(W); RtR=full(RtR); save('-v7',getenv('EIDORS_MAT'),'J','RtR','W','hp','ix'); disp(hp)

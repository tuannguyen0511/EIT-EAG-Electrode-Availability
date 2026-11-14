% EIT_EAG X2 classical preregistered restricted-channel inverse reconstruction.
% MATLAB/EIDORS. This script never writes into X1, REAL01, REAL02 or simulation.
% All numerical classical reconstructions must use the same fixed j2c2 prior
% and solver as datathuctien.m. Exact matrix/direct equivalence is hard checked.
clearvars; clc;
root = 'D:\Tuan\EIT\Deeplearning\EIT_EAG';
assert(isfolder(root),'X2C_HARD_STOP: Project root unavailable');
cd(root);
run_dir=fullfile(root,'04_runs','EAG_X2_classical');
assert(~exist(run_dir,'dir'),'X2C_HARD_STOP: Classical run exists, never overwrite');
assert(exist(fullfile(root,'06_prereg','X2_PREREG_V1.md'),'file')==2,'X2C_HARD_STOP: Prereg missing');
% Force Python read-only audit, including selective (not full) REAL01 MAT5 read.
command='python -B -u 03_scripts/21_x2_common.py --preflight-classical';
[rc,output]=system(command);
fprintf('%s\n',output);
assert(rc==0,'X2C_HARD_STOP: Python source/hash/REAL01 audit failed');
startup='D:\Tuan\EIT\eidors-v3.12-ng\eidors\eidors_startup.m';
assert(exist(startup,'file')==2,'X2C_HARD_STOP: EIDORS startup missing');
run(startup);
% Load frozen binary masks in a read-only way through a temporary .mat? MATLAB
% cannot read NPZ directly. Use Python to export a transient input into the
% new run directory only after all lock checks above.
mkdir(run_dir);
try
    % The Python exporter verifies frozen masks immediately before writing.
    [rc,output]=system('python -B -u 03_scripts/21_x2_classical_input.py');
    fprintf('%s\n',output);
    assert(rc==0,'X2C_HARD_STOP: Classical input builder failed');
    a=load(fullfile(run_dir,'classical_input.mat'));
    assert(all(size(a.masks)==[203,208]),'X2C_HARD_STOP: Mask input shape');
    assert(all(size(a.diff)==[101,208]),'X2C_HARD_STOP: Diff input shape');
    assert(all(a.masks(:)==0 | a.masks(:)==1),'X2C_HARD_STOP: Nonbinary mask');
    assert(all(isfinite(a.diff(:))),'X2C_HARD_STOP: Nonfinite voltage difference');
    masks=logical(a.masks);diffs=double(a.diff);
    assert(all(size(a.vh)==[101,208]) && all(size(a.vi)==[101,208]),'X2C_HARD_STOP: Real pair vectors missing');
    conditions=[true(1,208);masks]; % Full + all 203 canonical masks (204)
    case_ids=double(a.case_ids);mask_ids=a.mask_ids;
    X=zeros(101,204,64,64,'single');
    invm=mk_common_model('j2c2',16);
    invm.fwd_model.electrode=invm.fwd_model.electrode(1:16);
    invm.fwd_model.nodes=invm.fwd_model.nodes*10.5;
    invm.fwd_model.stimulation=mk_stim_patterns(16,1,'{ad}','{ad}', ...
        {'no_meas_current','no_rotate_meas'},20);
    invm.reconst_type='difference';
    invm.RtR_prior=@prior_gaussian_HPF;
    invm.solve=@inv_solve_diff_GN_one_step;
    % datathuctien.m: USE_DEFAULT_HYPERPARAM_MODE1=true, so do not set
    % hyperparameter.value=0.03. The fixed j2c2 default is retained.
    stims=invm.fwd_model.stimulation;
    assert(numel(stims)==16,'X2C_HARD_STOP: Stimulus count must be 16');
    assert(all(arrayfun(@(s)size(s.meas_pattern,1),stims)==13), ...
        'X2C_HARD_STOP: Expected 13 measured pairs per injection');
    for q=1:204
        keep=conditions(q,:);
        n=sum(keep);
        fprintf('X2C_MASK_START=%d/204 N_valid=%d\n',q,n);
        if n==0
            % No information. Report a zero reconstruction without extrapolation.
            X(:,q,:,:)=single(0);
            fprintf('X2C_EMPTY_MASK=%d\n',q);
            continue;
        end
        current=invm;
        newstim=stims([]);
        for j=1:16
            sel=keep((j-1)*13+(1:13));
            if any(sel)
                s=stims(j);
                s.meas_pattern=s.meas_pattern(sel,:);
                newstim(end+1)=s; %#ok<AGROW>
            end
        end
        current.fwd_model.stimulation=newstim;
        if isfield(current.fwd_model,'meas_select')
            current.fwd_model=rmfield(current.fwd_model,'meas_select');
        end
        % Ensure dropped channels are absent from the restricted model.
        c=fwd_solve(mk_image(current.fwd_model,1));
        assert(numel(c.meas)==n, ...
            sprintf('X2C_HARD_STOP: Restricted measurement mismatch mask=%d',q));
        d=diffs(:,keep)';
        % Construct exact restricted GN linear operator using impulse responses.
        % Try multiple input columns; fall back to individual basis solves only
        % when EIDORS release does not vectorize the one-step inverse.
        try
            one=inv_solve(current,zeros(n,n),eye(n));
            operator=double(one.elem_data);
            assert(size(operator,2)==n,'Nonvectorized one-step solver');
        catch
            probe=inv_solve(current,zeros(n,1),[1;zeros(n-1,1)]);
            operator=zeros(numel(probe.elem_data),n);
            operator(:,1)=double(probe.elem_data(:));
            for j=2:n
                unit=zeros(n,1);unit(j)=1;
                basis=inv_solve(current,zeros(n,1),unit);
                operator(:,j)=double(basis.elem_data(:));
            end
        end
        assert(all(isfinite(operator(:))),'X2C_HARD_STOP: Nonfinite operator');
        % Mandatory no-shortcut equivalence with direct inv_solve.
        truth=inv_solve(current,zeros(n,1),d(:,1));
        truth_real=inv_solve(current,double(a.vh(1,keep))',double(a.vi(1,keep))');
        errpair=norm(double(truth_real.elem_data(:))-double(truth.elem_data(:)))/max(norm(double(truth_real.elem_data(:))),eps);
        assert(errpair<=1e-6,sprintf('X2C_HARD_STOP: Real vh/vi vs delta-only differ for mask=%d err=%.6g',q,errpair));
        pred=operator*d(:,1);
        err=norm(pred-double(truth.elem_data(:)))/max(norm(double(truth.elem_data(:))),eps);
        fprintf('X2C_OPERATOR_RELERR=%d %.12g\n',q,err);
        assert(err<=1e-6, ...
            sprintf('X2C_HARD_STOP: Classical operator != direct inv_solve: mask=%d err=%.6g',q,err));
        all_elem=operator*d;
        for i=1:101
            img=truth;
            img.elem_data=all_elem(:,i);
            img.calc_colours.npoints=64;
            img.calc_slices.filter=ones(3)/9;
            frame=squeeze(calc_slices(img));
            assert(all(size(frame)==[64 64]),'X2C_HARD_STOP: calc_slices wrong resolution');
            assert(any(isfinite(frame(:))),'X2C_HARD_STOP: No finite pixels');
            frame(~isfinite(frame))=0; % Outside domain, for disk evaluation.
            X(i,q,:,:)=single(frame);
        end
        fprintf('X2C_MASK_PASS=%d/204\n',q);
    end
    outtmp=fullfile(run_dir,'classical_x64.pending.mat');
    assert(~exist(outtmp,'file'),'X2C_HARD_STOP: Pending output already exists');
    save(outtmp,'X','case_ids','mask_ids','-v7.3');
    target=fullfile(run_dir,'classical_x64.mat');
    assert(~exist(target,'file'),'X2C_HARD_STOP: Classical output already exists');
    [ok,msg]=movefile(outtmp,target);
    assert(ok,['X2C_HARD_STOP: ',msg]);
    % SHA/hash written separately by Python verification script.
    [rc,output]=system('python -B -u 03_scripts/21_x2_classical_input.py --finalize');
    fprintf('%s\n',output);
    assert(rc==0,'X2C_HARD_STOP: Classical output verification failed');
    fprintf('X2C_EXECUTION_COMPLETE cases=101 conditions=204\n');
catch ME
    fprintf(2,'X2C_HARD_STOP: %s\n',getReport(ME,'extended','hyperlinks','off'));
    rethrow(ME);
end

% EIT_EAG Phase X1/B. Run only after 20a_x1_audit.py PASS.
% MATLAB R2019b+; EIDORS required. No model training and no sealed access.
% Modify this ONE constant if your installed EIDORS startup path differs.
EIDORS_STARTUP = 'D:\Tuan\EIT\eidors-v3.12-ng\eidors\eidors_startup.m';

repo = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(repo,'04_runs','EAG_X1');
simdir = fullfile(repo,'02_data_sim','SIM_16EL_V1');
real01 = fullfile(repo,'01_data_real','REAL01_TBD');
real02 = fullfile(repo,'01_data_real','REAL02_Deng_79');
scriptpath = [mfilename('fullpath') '.m'];

xhard(isfile(EIDORS_STARTUP), ['EIDORS startup missing: ' EIDORS_STARTUP]);
xhard(isfolder(out) && isfile(fullfile(out,'audit_stage.json')), 'X1/A audit required');
xhard(~isfile(fullfile(out,'simulation_stage.json')), 'X1/B already completed');
xhard(~isfile(fullfile(repo,'05_reports','X1_16EL_PREP.md')), 'Final report already exists');
xhard(~contains(lower([repo out simdir real01 real02]),'evaluationdata'), 'Sealed path prohibited');
% Prevent post-start alterations to code or EIDORS startup identity.
code_sha = xsha(scriptpath);
lockfile = fullfile(out,'matlab_script_lock.json');
% R4 recovery: original R3 lock is immutable. Check separate amendment.
xhard(isfile(lockfile), 'Original R3 MATLAB lock missing; no recovery');
old = jsondecode(fileread(lockfile));
amendfile = fullfile(out, 'matlab_script_lock_amendment_R4.json');
xhard(isfile(amendfile), 'R4 amendment missing; no recovery');
amend = jsondecode(fileread(amendfile));
xhard(strcmp(old.script_sha256, ...
    '59cfadc3d4969ebc9406998be05b3b7bddd4886eabd417fb8c1cc2bf0146efcc'), ...
    'Original R3 script identity unexpected');
xhard(strcmp(amend.prior_script_sha256, old.script_sha256) && ...
      strcmp(amend.recovery_script_sha256, code_sha) && ...
      strcmp(amend.prior_lock_sha256, xsha(lockfile)) && ...
      strcmp(amend.eidors_startup_sha256, xsha(EIDORS_STARTUP)) && ...
      strcmp(old.eidors_startup_sha256, xsha(EIDORS_STARTUP)), ...
      'Locked MATLAB R4 amendment mismatch');
xhard(strcmp(amend.repair_reason, 'forward_mesh_not_finer_than_j2c2'), ...
      'Recovery reason mismatch');
fprintf('X1_R4_LOCK_AMENDMENT_PASS\n');
run(EIDORS_STARTUP);
xhard(exist('mk_common_model','file')==2 && exist('mk_stim_patterns','file')==2, ...
      'EIDORS functions not available after startup');

opts={'no_meas_current','no_rotate_meas'};
stim=mk_stim_patterns(16,1,'{ad}','{ad}',opts,1);
xhard(numel(stim)==16,'Expected exactly 16 injections');
[inj_pairs,meas_pairs,near_curr] = protocolPairs(stim);
protocol_file=fullfile(out,'protocol16.mat');
if ~isfile(protocol_file)
    xsave(protocol_file,struct('inj_pairs',inj_pairs,'meas_pairs',meas_pairs, ...
                              'near_curr',near_curr,'protocol_options',{opts}, ...
                              'order','injection-major; 16x13; no_meas_current; no_rotate_meas'));
else
    p=load(protocol_file,'inj_pairs','meas_pairs','near_curr');
    xhard(isequal(p.inj_pairs,inj_pairs) && isequal(p.meas_pairs,meas_pairs) && ...
          isequal(p.near_curr,near_curr),'Protocol file differs on resume');
end
fprintf('X1_PROTOCOL_PASS 16 injections x 13 measurements = 208\n');

% Geometric registration MUST be finalized before any simulation results.
regpath=fullfile(out,'registration.json');
invmdl=mk_common_model('j2c2',16);
invmdl.fwd_model.electrode=invmdl.fwd_model.electrode(1:16);
invmdl.fwd_model.nodes=invmdl.fwd_model.nodes*10.5;
invmdl.fwd_model.stimulation=mk_stim_patterns(16,1,'{ad}','{ad}',opts,20);
invmdl.reconst_type='difference';
invmdl.RtR_prior=@prior_gaussian_HPF;
invmdl.solve=@inv_solve_diff_GN_one_step;
if ~isfile(regpath)
    d01=load(fullfile(out,'real01_diff_22.mat'),'V_diff_22');
    xhard(isequal(size(d01.V_diff_22),[208,22]), 'REAL01 partial voltage shape invalid');
    real01_scores=zeros(22,8);
    reference = fwd_solve(mk_image(invmdl.fwd_model,1)).meas;
    reference=double(reference(:));
    xhard(numel(reference)==208 && all(isfinite(reference)), 'EIDORS reference 208 invalid');
    for ii=1:22
        gt=readmatrix(fullfile(real01,'_debug_manual_gt',sprintf('case_%02d',ii),'gt_mask_64.csv'));
        xhard(isequal(size(gt),[64,64]) && all(ismember(unique(gt(:)),[0,1])), ...
              sprintf('REAL01 GT invalid %d',ii));
        dv=double(d01.V_diff_22(:,ii));
        % Difference reconstruction uses only the measured vi-vh; the
        % synthetic homogeneous reference cancels in this one-step solver.
        x_img=recon64(invmdl,reference,reference+dv);
        real01_scores(ii,:)=diceD8(x_img,gt);
    end
    [t1,m1,mean1]=registrationChoice(real01_scores,'REAL01');
    fprintf('X1_REG_REAL01 T%d margin=%.6f\n',t1,m1);
    real02_scores=zeros(79,8);
    for ii=1:79
        d=load(fullfile(real02,sprintf('eit_real_%02d.mat',ii)), ...
               'x_img','gt_mask_64');
        xhard(isequal(size(d.x_img),[64,64]) && ...
              isequal(size(d.gt_mask_64),[64,64]), ...
              sprintf('REAL02 grid mismatch case=%d',ii));
        real02_scores(ii,:)=diceD8(d.x_img,d.gt_mask_64);
    end
    [t2,m2,mean2]=registrationChoice(real02_scores,'REAL02');
    fprintf('X1_REG_REAL02 T%d margin=%.6f\n',t2,m2);
    reg = struct('status','REGISTERED','transform_convention', ...
                 'T1..T4=rot90(0..3); T5..T8=rot90(fliplr(img),0..3)', ...
                 'simulation_image_frame','EIDORS calc_slices with 64 pixels', ...
                 'REAL01',struct('T',t1,'margin',m1,'mean_dice',mean1), ...
                 'REAL02',struct('T',t2,'margin',m2,'mean_dice',mean2), ...
                 'real01_reconstruction','j2c2 GN one-step of measured voltage difference', ...
                 'gt_used_for_registration_only',true);
    xjson(regpath,reg);
else
    reg=jsondecode(fileread(regpath));
    xhard(strcmp(reg.status,'REGISTERED') && reg.REAL01.margin>=.05 && ...
          reg.REAL02.margin>=.05,'Frozen registration invalid');
end
fprintf('X1_REGISTRATION_PASS\n');

% Select a preregistered 2D circular DistMesh forward model finer than
% the fixed j2c2 REAL02 registration reconstruction mesh.
% Check candidate resolutions rather than assuming alphabetic mesh order.
n_recon_elem = size(invmdl.fwd_model.elems,1);
rng(20261111,'twister'); % fixed forward-mesh candidate generation
model_options = {'g2d4c', 'h2d4c', 'i2d4c', 'j2d4c'};
forward_model_id = '';
for model_index = 1:numel(model_options)
    model_name = model_options{model_index};
    try
        candidate = mk_common_model(model_name,16);
        if isfield(candidate,'fwd_model')
            candidate_fm = candidate.fwd_model;
        else
            candidate_fm = candidate;
        end
        n_candidate = size(candidate_fm.elems,1);
        fprintf('X1_FORWARD_MESH_CANDIDATE=%s elems=%d recon=%d\n', ...
                model_name,n_candidate,n_recon_elem);
        if n_candidate > n_recon_elem && numel(candidate_fm.electrode)==16
            im=candidate;
            fm=candidate_fm;
            forward_model_id=model_name;
            break;
        end
    catch candidate_error
        fprintf('X1_FORWARD_MESH_UNAVAILABLE=%s reason=%s\n', ...
                model_name,candidate_error.message);
    end
end
xhard(~isempty(forward_model_id), ...
      'No valid 16-electrode forward mesh finer than j2c2');
fm.stimulation=stim;
for j=1:16
    fm.electrode(j).z_contact=.01;
end
xhard(size(fm.elems,1) > n_recon_elem, ...
      'Forward mesh must be finer than reconstruction mesh');
fprintf('X1_FORWARD_MESH_SELECTED=%s n_elem=%d recon_elem=%d\n', ...
        forward_model_id,size(fm.elems,1),n_recon_elem);
xy=double(fm.nodes(:,1:2));
tri=double(fm.elems(:,1:3));
cent=(xy(tri(:,1),:)+xy(tri(:,2),:)+xy(tri(:,3),:))/3;
areas=.5*abs((xy(tri(:,2),1)-xy(tri(:,1),1)).* ...
           (xy(tri(:,3),2)-xy(tri(:,1),2))- ...
           (xy(tri(:,3),1)-xy(tri(:,1),1)).* ...
           (xy(tri(:,2),2)-xy(tri(:,1),2)));
xhard(all(areas>0) && max(sqrt(sum(xy.^2,2)))>0.99, ...
      'Forward-mesh element geometry invalid');
background=0.745; z0=.01;
hom=mk_image(fm,background*ones(size(fm.elems,1),1));
hom.fwd_model=fm;
Uref=double(fwd_solve(hom).meas(:));
xhard(numel(Uref)==208 && all(isfinite(Uref)), 'Homogeneous Uref invalid');
urefpath=fullfile(out,'Uref16.mat');
if ~isfile(urefpath)
    xsave(urefpath,struct('Uref',Uref,'background',background,'z0',z0));
else
    q=load(urefpath,'Uref');
    xhard(isequal(q.Uref,Uref),'Homogeneous reference changed on resume');
end
fprintf('X1_FORWARD_MESH n_elem=%d n_nodes=%d\n',size(fm.elems,1),size(fm.nodes,1));

jacfile=fullfile(out,'J16.mat');
if ~isfile(jacfile)
    J16=full(calc_jacobian(hom));
    xhard(isequal(size(J16),[208,size(fm.elems,1)]) && all(isfinite(J16(:))), ...
          'J16 dimensions/nonfinite invalid');
    xsave(jacfile,struct('J16',J16,'element_areas',areas,'element_centroids',cent, ...
                         'elements',tri,'nodes',xy,'sigma0',background,'z0',z0));
else
    j=whos('-file',jacfile);
    xhard(any(strcmp({j.name},'J16')), 'J16 existing artifact invalid');
end
fprintf('X1_JACOBIAN_PASS\n');

contactfile=fullfile(out,'contact_library_16.mat');
if ~isfile(contactfile)
    rng(160016,'twister');
    D=zeros(208,4000,'single');
    delta_z=zeros(16,4000,'single');
    e_fraction=zeros(4000,1);
    for n=1:4000
        dz=zeros(16,1);
        if rand<.7
            dz=dz + z0*10^(-3+3.5*rand); % relative to z0
        end
        for e=1:16
            if rand<.3, dz(e)=dz(e)+z0*10^(-3+3.5*rand); end
        end
        modim=hom;
        for e=1:16, modim.fwd_model.electrode(e).z_contact=z0+dz(e); end
        d=double(fwd_solve(modim).meas(:))-Uref;
        xhard(numel(d)==208 && all(isfinite(d)),'Contact response invalid');
        D(:,n)=single(d); delta_z(:,n)=single(dz);
        sq=d.^2;
        e_fraction(n)=sum(sq(near_curr))/max(sum(sq),eps);
        if mod(n,100)==0, fprintf('X1_CONTACT_PROGRESS=%d/4000\n',n); end
    end
    fraction_adjacent_median=median(e_fraction);
    fraction_other_median=median(1-e_fraction);
    xsave(contactfile,struct('D',D,'delta_z',delta_z, ...
        'fraction_adjacent_median',fraction_adjacent_median, ...
        'fraction_other_median',fraction_other_median, ...
        'near_current_channel_mask',near_curr,'seed',160016));
else
    c=load(contactfile,'fraction_adjacent_median','fraction_other_median');
    fraction_adjacent_median=c.fraction_adjacent_median;
    fraction_other_median=c.fraction_other_median;
end
fprintf('X1_CONTACT_LIBRARY_PASS adj=%.6f other=%.6f\n', ...
        fraction_adjacent_median,fraction_other_median);

% Chunk commit protocol: every committed chunk has an immutable manifest row.
% If rerun, verify each recorded SHA before reusing it; reject orphan files.
if ~isfolder(simdir), mkdir(simdir); end
chunk_count=52; chunk_size=1000;
manifestpath=fullfile(simdir,'manifest.csv');
old_rows=readChunkManifest(manifestpath);
xhard(size(old_rows,1)<=chunk_count,'Too many committed chunks');
for ci=0:chunk_count-1
    name=sprintf('chunk_%03d.mat',ci);
    filename=fullfile(simdir,name);
    pending=[filename '.tmp'];
    xhard(~isfile(pending),['Uncommitted pending chunk; inspect manually: ' pending]);
    if ci<size(old_rows,1)
        xhard(strcmp(old_rows{ci+1,1},name) && isfile(filename), ...
              'Committed chunk missing/incorrect order');
        xhard(strcmp(old_rows{ci+1,2},xsha(filename)), 'Committed chunk hash mismatch');
        fprintf('X1_CHUNK_VERIFIED=%d/52\n',ci+1);
        continue;
    end
    xhard(ci==size(old_rows,1) && ~isfile(filename), ...
          'Unmanifested existing chunk; refuse overwrite');
    chunk_id=uint32(ci*chunk_size + (1:chunk_size));
    seeds=uint32(200000)+chunk_id;
    U=zeros(208,chunk_size,'single');
    gt64=zeros(64,64,chunk_size,'uint8');
    gt256=zeros(256,256,chunk_size,'uint8');
    object_counts=zeros(1,chunk_size,'uint8');
    params=cell(1,chunk_size);
    for ii=1:chunk_size
        rng(double(seeds(ii)),'twister');
        shapes=generatePhantom(); % source generator unchanged, radius 0.115
        shapes=rescaleShapes(shapes); % map KTC R=0.115 onto unit disk
        sigma=background*ones(size(fm.elems,1),1);
        for ss=1:numel(shapes)
            inside=insideShape(cent(:,1),cent(:,2),shapes(ss));
            sigma(inside)=shapes(ss).sigma;
        end
        ph=mk_image(fm,sigma);
        u=double(fwd_solve(ph).meas(:));
        xhard(numel(u)==208 && all(isfinite(u)),'Nonfinite simulated signal');
        U(:,ii)=single(u);
        gt64(:,:,ii)=renderGT(shapes,64);
        gt256(:,:,ii)=renderGT(shapes,256);
        object_counts(ii)=uint8(numel(shapes));
        params{ii}=shapes;
        if mod(ii,100)==0
            fprintf('X1_SIM_CHUNK=%d/52 SAMPLE=%d/1000\n',ci+1,ii);
        end
    end
    xsave(filename,struct('U',U,'gt64',gt64,'gt256',gt256, ...
        'params',{params},'seed',seeds,'id',chunk_id,'n_samples',chunk_size));
    old_rows(end+1,:)={name,xsha(filename),chunk_size}; %#ok<AGROW>
    writeChunkManifest(manifestpath,old_rows);
    fprintf('X1_SIM_CHUNK_COMMIT=%d/52 SHA256=%s\n',ci+1,old_rows{end,2});
end
splitpath=fullfile(simdir,'split.csv');
if ~isfile(splitpath)
    f=fopen([splitpath '.tmp'],'wt'); xhard(f>=0,'Cannot open split tmp');
    fprintf(f,'id,split\n');
    for i=1:52000
        if i<=50000, s='train'; elseif i<=51000, s='val'; else, s='test'; end
        fprintf(f,'%d,%s\n',i,s);
    end
    fclose(f); moveAtomic([splitpath '.tmp'],splitpath);
end
xhard(size(old_rows,1)==52 && isfile(splitpath),'Simulation incomplete');
xhard(numel(unique(old_rows(:,1)))==52,'Duplicate chunks');
stage=struct('status','SIM_COMPLETE','script_sha256',code_sha, ...
    'registration_sha256',xsha(regpath),'protocol_sha256',xsha(protocol_file), ...
    'contact_sha256',xsha(contactfile),'jacobian_sha256',xsha(jacfile), ...
    'Uref_sha256',xsha(urefpath),'manifest_sha256',xsha(manifestpath), ...
    'split_sha256',xsha(splitpath),'train',50000,'val',1000,'test',1000, ...
    'n_chunks',52,'n_measurements',208, ...
    'forward_mesh',forward_model_id,'inverse_registration_mesh','j2c2', ...
    'forward_n_elem',size(fm.elems,1),'registration_n_elem',n_recon_elem, ...
    'forward_mesh_rng_seed',20261111, ...
    'amendment_R4_sha256',xsha(amendfile), ...
    'fraction_adjacent_median',fraction_adjacent_median, ...
    'fraction_other_median',fraction_other_median);
xjson(fullfile(out,'simulation_stage.json'),stage);
fprintf('X1_SIMULATION_PASS=52000/52000\n');
fprintf('X1_STAGE_B_COMPLETE\n');

function xhard(tf,msg)
    if ~tf, error('HARD_STOP: %s',msg); end
end
function sha=xsha(file)
    xhard(isfile(file),['Missing hash input: ' file]);
    md=java.security.MessageDigest.getInstance('SHA-256');
    f=fopen(file,'rb'); xhard(f>=0,['Cannot read: ' file]);
    cleanup=onCleanup(@() fclose(f));
    while ~feof(f)
        bytes=fread(f,1024*1024,'*uint8');
        if ~isempty(bytes),md.update(bytes);end
    end
    b=typecast(md.digest(),'uint8');
    sha=lower(reshape(dec2hex(b,2).',1,[]));
end
function moveAtomic(a,b)
    xhard(~isfile(b),['Output exists: ' b]);
    [ok,msg]=movefile(a,b);
    xhard(ok,['Atomic move failed: ' msg]);
end
function xsave(p,vars)
    xhard(~isfile(p) && ~isfile([p '.tmp']),['Output occupied: ' p]);
    save([p '.tmp'],'-struct','vars','-v7.3');
    moveAtomic([p '.tmp'],p);
end
function xjson(p,rec)
    xhard(~isfile(p) && ~isfile([p '.tmp']),['JSON output occupied: ' p]);
    f=fopen([p '.tmp'],'wt'); xhard(f>=0,'JSON fopen failed');
    fprintf(f,'%s\n',jsonencode(rec)); fclose(f);
    moveAtomic([p '.tmp'],p);
end
function [inj,meas,near]=protocolPairs(stim)
    inj=zeros(16,2); meas=zeros(16,13,2); near=false(208,1);
    for i=1:16
        x=full(stim(i).stim_pattern(:));
        a=find(x>0); b=find(x<0);
        xhard(numel(a)==1 && numel(b)==1,'Invalid injection pattern');
        inj(i,:)=[a b];
        M=full(stim(i).meas_pattern);
        xhard(isequal(size(M),[13,16]),'Expected 13 measurement pairs');
        for j=1:13
            aa=find(M(j,:)>0); bb=find(M(j,:)<0);
            xhard(numel(aa)==1 && numel(bb)==1,'Invalid measurement pattern');
            xhard(~any(ismember([aa bb],[a b])),'On-current measurement detected');
            meas(i,j,:)=[aa bb];
            idx=(i-1)*13+j;
            near(idx)=any(ismember([aa bb],mod([a-2,a,b-2,b],16)+1));
        end
    end
    xhard(sum(near)>0 && sum(~near)>0,'Adjacency groups empty');
end
function img=recon64(invmdl,vh,vi)
    r=inv_solve(invmdl,double(vh(:)),double(vi(:)));
    r.calc_colours.npoints=64;
    r.calc_slices.filter=ones(3)/9;
    img=squeeze(calc_slices(r));
    if ndims(img)>2,img=img(:,:,1);end
    xhard(isequal(size(img),[64,64]) && any(isfinite(img(:))), ...
          'EIDORS calc_slices 64 invalid');
end
function scores=diceD8(img,gt)
    x=abs(double(img)); gt=logical(gt);
    x(~isfinite(x))=-Inf;
    q=nnz(gt); xhard(q>0 && q<nnz(isfinite(x)),'GT top-q invalid');
    [~,order]=sort(x(:),'descend');
    m=false(64,64); m(order(1:q))=true;
    scores=zeros(1,8);
    for t=1:8
        z=applyD8(m,t);
        scores(t)=2*nnz(z & gt)/(nnz(z)+q);
    end
end
function x=applyD8(x,t)
    if t>4,x=fliplr(x);t=t-4;end
    x=rot90(x,t-1);
end
function [t,margin,means]=registrationChoice(scores,name)
    xhard(all(isfinite(scores(:))),'Nonfinite registration scores');
    means=mean(scores,1);
    [ranked,ix]=sort(means,'descend');
    t=ix(1);margin=ranked(1)-ranked(2);
    xhard(margin>=.05,sprintf('%s ambiguous registration: T%d margin %.6f',name,t,margin));
end
function shapes=rescaleShapes(shapes)
    for j=1:numel(shapes)
        shapes(j).center=shapes(j).center/.115;
        shapes(j).radius_eq=shapes(j).radius_eq/.115;
        shapes(j).a=shapes(j).a/.115;
        shapes(j).b=shapes(j).b/.115;
        shapes(j).vertices=shapes(j).vertices/.115;
        shapes(j).extent=shapes(j).extent/.115;
    end
end
function gt=renderGT(shapes,n)
    x=-1+((0:n-1)+.5)*(2/n);
    y=1-((0:n-1)+.5)*(2/n);
    [X,Y]=meshgrid(x,y);
    gt=zeros(n,n,'uint8');
    for j=1:numel(shapes)
        inside=insideShape(X,Y,shapes(j));
        gt(inside)=uint8(shapes(j).class_id);
    end
    gt(hypot(X,Y)>1)=0;
end
function rows=readChunkManifest(p)
    rows=cell(0,3);
    if ~isfile(p),return;end
    T=readtable(p,'TextType','string');
    xhard(all(ismember({'file','sha256','n_samples'},T.Properties.VariableNames)), ...
          'Chunk manifest schema invalid');
    rows=[cellstr(T.file),cellstr(T.sha256),num2cell(T.n_samples)];
end
function writeChunkManifest(p,rows)
    tmp=[p '.tmp'];xhard(~isfile(tmp),'Existing pending manifest');
    f=fopen(tmp,'wt');xhard(f>=0,'Manifest fopen');
    fprintf(f,'file,sha256,n_samples\n');
    for j=1:size(rows,1)
        fprintf(f,'%s,%s,%d\n',rows{j,1},rows{j,2},rows{j,3});
    end
    fclose(f);
    [ok,msg]=movefile(tmp,p,'f'); xhard(ok,['Manifest atomic replacement failed: ' msg]);
end

% Original generator functions preserved verbatim from 03_sim_generate.m.
function p = shapeTemplate()
    p = struct( ...
        'kind', '', ...
        'class_id', 0, ...
        'sigma', 0, ...
        'center', [0,0], ...
        'theta', 0, ...
        'radius_eq', 0, ...
        'a', 0, ...
        'b', 0, ...
        'vertices', zeros(0,2), ...
        'extent', 0);
end

function shapes = generatePhantom()
    R = 0.115;
    target = randi([1,4]);
    shapes = repmat(shapeTemplate(), 0, 1);
    kinds = {'circle','ellipse','rectangle','polygon'};

    for obj = 1:target
        accepted = false;

        for attempt = 1:200
            p = shapeTemplate();
            p.kind = kinds{randi(4)};
            p.class_id = randi([1,2]);
            if p.class_id == 1
                p.sigma = 0.025 + (0.125-0.025)*rand;
            else
                p.sigma = 5.0 + rand;
            end

            p.radius_eq = (0.10 + 0.25*rand)*R;
            p.theta = 2*pi*rand;
            ratio = 0.65 + 0.70*rand;

            switch p.kind
                case 'circle'
                    p.a = p.radius_eq;
                    p.b = p.radius_eq;
                    p.extent = p.radius_eq;

                case 'ellipse'
                    p.a = p.radius_eq * sqrt(ratio);
                    p.b = p.radius_eq / sqrt(ratio);
                    p.extent = max(p.a,p.b);

                case 'rectangle'
                    p.a = sqrt(pi)*p.radius_eq*sqrt(ratio)/2;
                    p.b = sqrt(pi)*p.radius_eq/sqrt(ratio)/2;
                    p.extent = hypot(p.a,p.b);

                case 'polygon'
                    n = randi([5,8]);
                    angles = (0:n-1)' * 2*pi/n + ...
                        (rand(n,1)-0.5)*(pi/n);
                    angles = sort(angles);
                    radii = 0.75 + 0.50*rand(n,1);
                    v = [radii.*cos(angles), ...
                         radii.*sin(angles)];
                    area = polyarea(v(:,1),v(:,2));
                    assert(area > 0);
                    v = v * sqrt(pi*p.radius_eq^2/area);
                    p.vertices = v;
                    p.extent = max(vecnorm(v,2,2));
            end

            maxCenter = 0.9*R - p.extent;
            if maxCenter <= 0
                continue;
            end
            angle = 2*pi*rand;
            radius = sqrt(rand)*maxCenter;
            p.center = radius*[cos(angle),sin(angle)];

            good = true;
            for j = 1:numel(shapes)
                distance = norm(p.center - shapes(j).center);
                required = p.extent + shapes(j).extent + 0.005;
                if distance < required
                    good = false;
                    break;
                end
            end

            if good
                shapes(end+1,1) = p; %#ok<AGROW>
                accepted = true;
                break;
            end
        end

        % Maximum 200 attempts; reduce object count if no placement.
        if ~accepted
            break;
        end
    end

    assert(~isempty(shapes), ...
        'HARD: failed to place even the first object');
end

function inside = insideShape(x, y, p)
    dx = x - p.center(1);
    dy = y - p.center(2);
    c = cos(p.theta);
    s = sin(p.theta);

    % Inverse rotation: world coordinates -> local shape coordinates.
    lx = c.*dx + s.*dy;
    ly = -s.*dx + c.*dy;

    switch p.kind
        case {'circle','ellipse'}
            inside = (lx./p.a).^2 + (ly./p.b).^2 <= 1;
        case 'rectangle'
            inside = abs(lx) <= p.a & abs(ly) <= p.b;
        case 'polygon'
            inside = inpolygon( ...
                lx, ly, p.vertices(:,1), p.vertices(:,2));
        otherwise
            error('HARD: Unknown shape kind');
    end
end


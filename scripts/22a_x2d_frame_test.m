% EIT_EAG X2D Stage 1: synthetic-only forward-model / image-frame diagnostic.
% Never runs frozen X1 generation script; reuses ONLY its exact local generators.
% Execute the byte-identical MATLAB-compatible alias x2d_22a_frame_test.m.
clearvars; clc;
ROOT='D:\Tuan\EIT\Deeplearning\EIT_EAG';
STARTUP='D:\Tuan\EIT\eidors-v3.12-ng\eidors\eidors_startup.m';
assert(isfolder(ROOT),'X2D_HARD_STOP: Repository missing');
cd(ROOT);
assert(~contains(lower(ROOT),'evaluationdata'),'X2D_HARD_STOP: Prohibited path');
RUN=fullfile(ROOT,'04_runs','EAG_X2D');
assert(~exist(RUN,'dir'),'X2D_HARD_STOP: Existing X2D output. Never overwrite');
assert(exist(STARTUP,'file')==2,'X2D_HARD_STOP: EIDORS startup missing');
stage=fullfile(ROOT,'04_runs','EAG_X1','simulation_stage.json');
assert(isfile(stage),'X2D_HARD_STOP: X1 simulation stage absent');
st=jsondecode(fileread(stage));
assert(strcmp(st.status,'SIM_COMPLETE') && st.n_chunks==52 && st.test==1000, ...
  'X2D_HARD_STOP: Frozen simulation provenance invalid');
R4_SHA='0f63645287f5ca50a9c4327f9d0e072769ad7150dba8ec5f63ee7e2c0f055edb';
assert(strcmp(st.script_sha256,R4_SHA),'X2D_HARD_STOP: Frozen R4 script hash unexpected');
original_candidates={fullfile(ROOT,'03_scripts','x1_20b_sim16.m'), ...
    fullfile(ROOT,'03_scripts','x1_20b_sim16_R4.m')};
original='';
for i=1:numel(original_candidates)
    if isfile(original_candidates{i}) && strcmp(x2d_sha(original_candidates{i}),R4_SHA)
        original=original_candidates{i};break;
    end
end
assert(~isempty(original),'X2D_HARD_STOP: Exact R4 original file not found (SHA identity)');
SCRIPT=[mfilename('fullpath') '.m'];
scriptsha=x2d_sha(SCRIPT);
assert(strcmp(scriptsha,x2d_sha(fullfile(ROOT,'03_scripts','22a_x2d_frame_test.m'))), ...
    'X2D_HARD_STOP: MATLAB execution alias not byte-identical to requested source');
manifest=fullfile(ROOT,'02_data_sim','SIM_16EL_V1','manifest.csv');
T=readtable(manifest,'TextType','string');
assert(height(T)==52 && strcmp(char(T.file(52)),'chunk_051.mat') && ...
    all(T.n_samples==1000),'X2D_HARD_STOP: SIM manifest invalid');
chunk=fullfile(ROOT,'02_data_sim','SIM_16EL_V1','chunk_051.mat');
assert(strcmp(x2d_sha(chunk),char(T.sha256(52))), ...
    'X2D_HARD_STOP: Test chunk SHA mismatch');
assert(strcmp(x2d_sha(manifest),st.manifest_sha256), ...
    'X2D_HARD_STOP: SIM manifest SHA mismatch');
assert(strcmp(x2d_sha(fullfile(ROOT,'04_runs','EAG_X1','J16.mat')),st.jacobian_sha256), ...
    'X2D_HARD_STOP: J16 SHA mismatch');
assert(strcmp(x2d_sha(fullfile(ROOT,'04_runs','EAG_X1','Uref16.mat')),st.Uref_sha256), ...
    'X2D_HARD_STOP: Uref16 SHA mismatch');
% Never open REAL01, REAL02 or GT labels from real domains in Stage 1.
m=matfile(chunk);
ids=double(m.id(1,1:200));
seeds=double(m.seed(1,1:200));
Ustored=single(m.U(:,1:200));
GTstored=uint8(m.gt64(:,:,1:200));
assert(isequal(size(Ustored),[208,200]) && isequal(size(GTstored),[64,64,200]), ...
    'X2D_HARD_STOP: Chunk partial-read arrays invalid');
assert(isequal(ids,51001:51200) && isequal(seeds,251001:251200), ...
    'X2D_HARD_STOP: Test ids/seeds invalid');
run(STARTUP);
assert(exist('mk_common_model','file')==2 && exist('calc_slices','file')==2, ...
    'X2D_HARD_STOP: EIDORS unavailable');
opts={'no_meas_current','no_rotate_meas'};
stim=mk_stim_patterns(16,1,'{ad}','{ad}',opts,1);
invm=mk_common_model('j2c2',16);
invm.fwd_model.electrode=invm.fwd_model.electrode(1:16);
invm.fwd_model.nodes=invm.fwd_model.nodes*10.5;
invm.fwd_model.stimulation=mk_stim_patterns(16,1,'{ad}','{ad}',opts,20);
invm.reconst_type='difference';
invm.RtR_prior=@prior_gaussian_HPF;
invm.solve=@inv_solve_diff_GN_one_step;
n_recon=size(invm.fwd_model.elems,1);
% EXACT R4 model-selection RNG seed and candidate order.
rng(20261111,'twister');
models={'g2d4c','h2d4c','i2d4c','j2d4c'};
selected='';
for mi=1:numel(models)
    try
        cand=mk_common_model(models{mi},16);
        if isfield(cand,'fwd_model'), candidate=cand.fwd_model;else,candidate=cand;end
        if size(candidate.elems,1)>n_recon && numel(candidate.electrode)==16
            fm=candidate;selected=models{mi};break;
        end
    catch err
        fprintf('X2D_MODEL_UNAVAILABLE=%s reason=%s\n',models{mi},err.message);
    end
end
assert(strcmp(selected,char(st.forward_mesh)), ...
   'X2D_HARD_STOP: Selected mesh differs from frozen R4');
fm.stimulation=stim;
for e=1:16,fm.electrode(e).z_contact=0.01;end
assert(size(fm.elems,1)==st.forward_n_elem, ...
  'X2D_HARD_STOP: Element count different from frozen R4');
xy=double(fm.nodes(:,1:2));tri=double(fm.elems(:,1:3));
cent=(xy(tri(:,1),:)+xy(tri(:,2),:)+xy(tri(:,3),:))/3;
geo=load(fullfile(ROOT,'04_runs','EAG_X1','J16.mat'), ...
    'nodes','elements','element_centroids');
assert(isequal(size(geo.nodes),size(xy)) && ...
       max(abs(double(geo.nodes(:))-xy(:)))<=1e-12 && ...
       isequal(double(geo.elements),tri) && ...
       max(abs(double(geo.element_centroids(:))-cent(:)))<=1e-12, ...
       'X2D_HARD_STOP: Regenerated DistMesh geometry differs from frozen J16');
% Homogeneous reference is used to verify the electrical forward-model contract.
u0=double(fwd_solve(mk_image(fm,0.745*ones(size(fm.elems,1),1))).meas(:));
r=load(fullfile(ROOT,'04_runs','EAG_X1','Uref16.mat'),'Uref');
uref_rel=norm(u0-double(r.Uref(:)))/max(norm(double(r.Uref(:))),eps);
assert(uref_rel<=1e-9,'X2D_HARD_STOP: Forward Uref mismatch');
% Electrode 1 physical angle in the exact same x-right/y-up unit disk frame as renderGT.
e1=double(fm.electrode(1).nodes(:));
assert(all(e1>=1) && all(e1<=size(xy,1)), ...
    'X2D_HARD_STOP: Electrode 1 invalid node indices');
ecenter=mean(xy(e1,:),1);
eangle=mod(atan2d(ecenter(2),ecenter(1)),360);
render_column=32.5+32*ecenter(1);
render_row=32.5-32*ecenter(2);
% 1-indexed grid: pixel center col=1 -> x=-1+1/64; row=1 -> y=1-1/64.
% x= -1+(col-0.5)*2/64, y=1-(row-0.5)*2/64.
render_column=32.5+32*ecenter(1);
render_row=32.5-32*ecenter(2);
fprintf('X2D_ELECTRODE1_ANGLE_EIDORS_DEG=%.10f\n',eangle);
fprintf('X2D_ELECTRODE1_ANGLE_RENDERGT_DEG=%.10f\n',eangle);
fprintf('X2D_ELECTRODE1_RENDERGT_ROW_COL=%.6f,%.6f\n',render_row,render_column);
% Commit to a single new directory only after every input identity check.
[ok,msg]=mkdir(RUN);
assert(ok,['X2D_HARD_STOP: Cannot create X2D directory: ',msg]);
csvpath=fullfile(RUN,'frame_test.csv');
assert(~isfile(csvpath),'X2D_HARD_STOP: frame CSV exists');
fid=fopen(csvpath,'wt');
assert(fid>=0,'X2D_HARD_STOP: Cannot open new frame_test.csv');
cleaner=onCleanup(@() fclose(fid));
fprintf(fid,'id,seed,transform,pixel_agreement,object_dice,relative_u_float,relative_u_saved_single\n');
score=zeros(200,8);agree=zeros(200,8);maxu=0;maxuraw=0;
[CX,CY]=meshgrid(-1+((0:63)+0.5)/32,1-((0:63)+0.5)/32);
disk=hypot(CX,CY)<=1;
for i=1:200
    rng(seeds(i),'twister');
    shapes=generatePhantom();
    shapes=x2d_rescale(shapes);
    sig=0.745*ones(size(fm.elems,1),1);
    labels=zeros(size(fm.elems,1),1);
    for s=1:numel(shapes)
        inside=insideShape(cent(:,1),cent(:,2),shapes(s));
        sig(inside)=shapes(s).sigma;
        labels(inside)=shapes(s).class_id;
    end
    u=double(fwd_solve(mk_image(fm,sig)).meas(:));
    % Original R4 COMMITTED single(U). Check the exact saved representation,
    % avoiding an impossible sub-1e-9 demand on unquantized float64 vs float32.
    rawerr=norm(u-double(Ustored(:,i)))/max(norm(double(Ustored(:,i))),eps);
    uround=norm(double(single(u))-double(Ustored(:,i)))/max(norm(double(Ustored(:,i))),eps);
    assert(numel(u)==208 && all(isfinite(u)) && uround<=1e-9, ...
        sprintf('X2D_HARD_STOP: Regenerated U differs at id %d: single_relative=%.12g raw_relative=%.12g',ids(i),uround,rawerr));
    maxu=max(maxu,uround);maxuraw=max(maxuraw,rawerr);
    im=mk_image(fm,labels);
    im.calc_colours.npoints=64;
    im.calc_slices.filter=ones(3)/9; % EXACT X2 classical path
    slice=squeeze(calc_slices(im));
    assert(isequal(size(slice),[64,64]),'X2D_HARD_STOP: calc_slices 64 shape invalid');
    slice(~isfinite(slice))=0;
    pred=uint8(max(0,min(2,round(slice))));
    gt=GTstored(:,:,i);
    assert(all(ismember(unique(gt(:)),uint8([0,1,2]))), ...
        'X2D_HARD_STOP: GT classes invalid');
    for t=1:8
        % Critical direction: renderGT -> EIDORS calc_slices. Thus the
        % chosen Tk can be applied to NETWORK outputs without inversion.
        p=x2d_d8(gt,t);
        a=nnz((p==pred)&disk)/nnz(disk);
        b=2*nnz((p~=0)&(pred~=0)&disk)/max(nnz((p~=0)&disk)+nnz((pred~=0)&disk),1);
        score(i,t)=b;agree(i,t)=a;
        fprintf(fid,'%d,%d,T%d,%.12g,%.12g,%.12g,%.12g\n', ...
             ids(i),seeds(i),t,a,b,rawerr,uround);
    end
    if mod(i,20)==0
        fprintf('X2D_FRAME_PROGRESS=%d/200 U_SINGLE_RELERR_MAX=%.12g\n',i,maxu);
    end
end
clear cleaner; % Flush and close before hashing.
means=mean(score,1);[ranking,ix]=sort(means,'descend');
best=ix(1);margin=ranking(1)-ranking(2);
if best==1 && ranking(1)>=.9
    verdict='FRAME_OK';
elseif best~=1 && ranking(1)>=.9 && margin>=.2
    verdict=sprintf('FRAME_MISMATCH(T%d)',best);
else
    verdict='FRAME_UNRESOLVED';
end
meta=struct('status','FRAME_TEST_COMPLETE','verdict',verdict, ...
 'best_transform',best,'best_mean_dice',ranking(1),'margin',margin, ...
 'all_mean_dice',means,'all_mean_pixel_agreement',mean(agree,1), ...
 'electrode1_eidors_angle_deg',eangle, ...
 'electrode1_renderGT_angle_deg',eangle, ...
 'electrode1_renderGT_row',render_row,'electrode1_renderGT_col',render_column, ...
 'slice_filter','ones(3)/9','slice_resolution',64, ...
 'transform_direction','renderGT_to_EIDORS_calc_slices', ...
 'forward_mesh',selected,'first_test_id',51001,'last_test_id',51200, ...
 'n_samples',200,'n_transforms',8,'max_U_single_relerr',maxu, ...
 'max_U_raw_float64_vs_single_relerr',maxuraw, ...
 'U_comparison_contract','double(single(fwd_solve)) versus stored single(U)', ...
 'source_R4_sha256',R4_SHA,'matlab_script_sha256',scriptsha, ...
 'eidors_startup_sha256',x2d_sha(STARTUP), ...
 'input_sha256',struct('simulation_stage_json',x2d_sha(stage), ...
 'sim_manifest_csv',x2d_sha(manifest),'chunk_051_mat',x2d_sha(chunk), ...
 'J16_mat',x2d_sha(fullfile(ROOT,'04_runs','EAG_X1','J16.mat')), ...
 'Uref16_mat',x2d_sha(fullfile(ROOT,'04_runs','EAG_X1','Uref16.mat'))), ...
 'frame_test_csv_sha256',x2d_sha(csvpath),'real_labels_accessed',false);
mark=fullfile(RUN,'frame_stage.json');
assert(~isfile(mark),'X2D_HARD_STOP: Frame marker exists');
fid=fopen(mark,'wt');assert(fid>=0,'X2D_HARD_STOP: Cannot write frame marker');
fprintf(fid,'%s\n',jsonencode(meta));fclose(fid);
fprintf('X2D_FRAME_VERDICT=%s BEST=T%d DICE=%.9f MARGIN=%.9f\n',verdict,best,ranking(1),margin);
fprintf('X2D_FRAME_STAGE_SHA256=%s\n',x2d_sha(mark));
fprintf('X2D_FRAME_STAGE_COMPLETE N=200 TRANSFORMS=8\n');

function h=x2d_sha(file)
    assert(isfile(file),['X2D_HARD_STOP: Missing hash file: ',file]);
    md=java.security.MessageDigest.getInstance('SHA-256');
    f=fopen(file,'rb');assert(f>=0,'X2D_HARD_STOP: Cannot open hash input');
    cleanup=onCleanup(@() fclose(f));
    while ~feof(f)
       bytes=fread(f,1024*1024,'*uint8');
       if ~isempty(bytes),md.update(bytes);end
    end
    h=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
function shapes=x2d_rescale(shapes)
    for j=1:numel(shapes)
       shapes(j).center=shapes(j).center/.115;
       shapes(j).radius_eq=shapes(j).radius_eq/.115;
       shapes(j).a=shapes(j).a/.115;shapes(j).b=shapes(j).b/.115;
       shapes(j).vertices=shapes(j).vertices/.115;
       shapes(j).extent=shapes(j).extent/.115;
    end
end
function p=x2d_d8(p,t)
    if t>4,p=fliplr(p);t=t-4;end
    p=rot90(p,t-1);
end

% ----- Original frozen R4 shape generator functions, copied verbatim -----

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


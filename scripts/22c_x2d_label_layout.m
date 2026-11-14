% X2D Stage 1B: byte-exact MATLAB -> HDF5 label layout audit.
% SIMULATION labels only; no REAL01/REAL02/EvaluationData, no EIDORS needed.
% This file and x2d_22c_label_layout.m are byte-identical.
clearvars; clc;
ROOT='D:\Tuan\EIT\Deeplearning\EIT_EAG';
assert(isfolder(ROOT),'X2DL_HARD_STOP: Project root missing');
assert(~contains(lower(ROOT),'evaluationdata'),'X2DL_HARD_STOP: Forbidden path');
cd(ROOT);
R4_SHA='0f63645287f5ca50a9c4327f9d0e072769ad7150dba8ec5f63ee7e2c0f055edb';
STAGE1_SHA='2a6202ae6fb730c7453235a7b7dcd9603ff70e601fbd5d6bcc60574f53cacc3b';
SOURCE=fullfile(ROOT,'03_scripts','22c_x2d_label_layout.m');
ALIAS=fullfile(ROOT,'03_scripts','x2d_22c_label_layout.m');
assert(isfile(SOURCE) && isfile(ALIAS),'X2DL_HARD_STOP: Source/alias missing');
assert(strcmp(sha256_local(SOURCE),sha256_local(ALIAS)), ...
    'X2DL_HARD_STOP: MATLAB alias not byte-identical');
assert(strcmp(sha256_local([mfilename('fullpath') '.m']),sha256_local(SOURCE)), ...
    'X2DL_HARD_STOP: Running unexpected MATLAB file');
STAGE1=fullfile(ROOT,'04_runs','EAG_X2D','frame_stage.json');
assert(isfile(STAGE1) && strcmp(sha256_local(STAGE1),STAGE1_SHA), ...
    'X2DL_HARD_STOP: Original X2D frame-stage SHA mismatch');
frame=jsondecode(fileread(STAGE1));
assert(strcmp(frame.status,'FRAME_TEST_COMPLETE') && strcmp(frame.verdict,'FRAME_OK') && ...
    frame.best_transform==1 && frame.n_samples==200, ...
    'X2DL_HARD_STOP: X2D simulation frame not FRAME_OK');
stagefile=fullfile(ROOT,'04_runs','EAG_X1','simulation_stage.json');
stage=jsondecode(fileread(stagefile));
assert(strcmp(stage.status,'SIM_COMPLETE') && strcmp(stage.script_sha256,R4_SHA), ...
    'X2DL_HARD_STOP: Frozen R4 source identity differs');
r4valid=false;
for candidate={fullfile(ROOT,'03_scripts','x1_20b_sim16_R4.m'), ...
               fullfile(ROOT,'03_scripts','x1_20b_sim16.m')}
    if isfile(candidate{1}) && strcmp(sha256_local(candidate{1}),R4_SHA)
        r4valid=true;break;
    end
end
assert(r4valid,'X2DL_HARD_STOP: Frozen R4 file missing/mismatch');
simdir=fullfile(ROOT,'02_data_sim','SIM_16EL_V1');
manifestfile=fullfile(simdir,'manifest.csv');
assert(strcmp(sha256_local(manifestfile),stage.manifest_sha256), ...
    'X2DL_HARD_STOP: Simulation manifest changed');
manifest=readtable(manifestfile,'TextType','string');
assert(height(manifest)==52 && strcmp(char(manifest.file(52)),'chunk_051.mat'), ...
    'X2DL_HARD_STOP: Unexpected manifest structure');
chunkfile=fullfile(simdir,'chunk_051.mat');
chunkhash=sha256_local(chunkfile);
assert(strcmp(chunkhash,char(manifest.sha256(52))), ...
    'X2DL_HARD_STOP: Test chunk changed');
m=matfile(chunkfile);
ids=double(m.id(1,1:200));
assert(isequal(ids,51001:51200),'X2DL_HARD_STOP: Test IDs mismatch');
labels64=uint8(m.gt64(:,:,1:200));
labels256=uint8(m.gt256(:,:,1:200));
assert(isequal(size(labels64),[64,64,200]) && ...
       isequal(size(labels256),[256,256,200]), ...
       'X2DL_HARD_STOP: MATLAB labels dimensions invalid');
assert(all(ismember(unique(labels64(:)),uint8([0 1 2]))) && ...
       all(ismember(unique(labels256(:)),uint8([0 1 2]))), ...
       'X2DL_HARD_STOP: Unexpected SIM label classes');
RUN=fullfile(ROOT,'04_runs','EAG_X2D_LAYOUT_AUDIT');
assert(~exist(RUN,'dir'),'X2DL_HARD_STOP: Output exists: no overwrite');
[ok,msg]=mkdir(RUN);assert(ok,['X2DL_HARD_STOP: mkdir ',msg]);
for r=[64,256]
    path=fullfile(RUN,sprintf('matlab_gt%d_rowmajor.bin',r));
    f=fopen(path,'wb');assert(f>=0,['X2DL_HARD_STOP: fopen ',path]);
    if r==64,A=labels64;else,A=labels256;end
    for j=1:200
        n=fwrite(f, A(:,:,j).', 'uint8');
        assert(n==r*r,'X2DL_HARD_STOP: Short binary write');
    end
    assert(fclose(f)==0,'X2DL_HARD_STOP: fclose failed');
    d=dir(path);assert(d.bytes==200*r*r,'X2DL_HARD_STOP: Binary length invalid');
    fprintf('X2DL_MATLAB_EXPORT_N=%d RES=%d SHA256=%s\n', ...
       200,r,sha256_local(path));
end
meta=struct('status','MATLAB_ROW_MAJOR_EXPORT_COMPLETE', ...
    'first_test_id',51001,'last_test_id',51200,'n_samples',200, ...
    'source_sim_chunk_sha256',chunkhash, ...
    'r4_source_sha256',R4_SHA, 'x2d_frame_stage_sha256',STAGE1_SHA, ...
    'matlab_source_sha256',sha256_local(SOURCE), ...
    'matlab_gt64_sha256',sha256_local(fullfile(RUN,'matlab_gt64_rowmajor.bin')), ...
    'matlab_gt256_sha256',sha256_local(fullfile(RUN,'matlab_gt256_rowmajor.bin')), ...
    'serialization','Per sample transpose before fwrite, yielding canonical MATLAB row-major image order');
meta_path=fullfile(RUN,'matlab_export.json');
assert(~isfile(meta_path),'X2DL_HARD_STOP: Metadata exists');
f=fopen(meta_path,'wt');assert(f>=0,'X2DL_HARD_STOP: metadata fopen');
fprintf(f,'%s\n',jsonencode(meta));assert(fclose(f)==0,'X2DL_HARD_STOP: metadata fclose');
fprintf('X2DL_MATLAB_EXPORT_COMPLETE N=200 STAGE1=FRAME_OK\n');

function hex=sha256_local(p)
    assert(isfile(p),['X2DL_HARD_STOP: File missing: ',p]);
    assert(~contains(lower(p),'evaluationdata'),'X2DL_HARD_STOP: Forbidden path');
    md=java.security.MessageDigest.getInstance('SHA-256');
    f=fopen(p,'rb');assert(f>=0,['X2DL_HARD_STOP: Cannot read ',p]);
    cleaner=onCleanup(@()fclose(f));
    while ~feof(f)
        b=fread(f,4*1024*1024,'*uint8');
        if ~isempty(b),md.update(b);end
    end
    raw=typecast(md.digest(),'uint8');
    hex=lower(reshape(dec2hex(raw,2).',1,[]));
end

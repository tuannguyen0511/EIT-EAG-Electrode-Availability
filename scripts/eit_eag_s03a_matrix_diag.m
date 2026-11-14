% EIT_EAG S03a: read-only FEM reference diagnostic.
% Does not alter vendor code, pilot samples or frozen protocol.

repo = fileparts(fileparts(mfilename('fullpath')));
outDir = fullfile(repo, '04_runs', 'EAG_S03a_FEM_diagnostic');
assert(~exist(outDir, 'dir'), 'STOP: diagnostic run already exists');

vendor = fullfile(repo, '03_scripts', 'ktc_vendor_matlab');
meshFile = fullfile(vendor, 'Mesh_dense.mat');
refFile = fullfile(repo, '01_data_real', 'REAL03_KTC2023', ...
    'Codes_Python', 'Codes_Python', 'TrainingData', 'ref.mat');

assert(isfile(meshFile) && isfile(refFile), 'Missing inputs');
addpath(vendor);

d = load(meshFile, 'Mesh2');
r = load(refFile, 'Injref', 'Mpat');

sigma_mat = 0.745 * ones(size(d.Mesh2.g,1), 1);
z_mat = 1e-6 * ones(32,1);
fwd = EITFEM([], d.Mesh2, r.Injref, r.Mpat, ...
    true(2356,1), 1e-9);

U_mat = fwd.SolveForward(sigma_mat, z_mat);
A_mat = fwd.A;
b_mat = fwd.b;
theta_mat = fwd.theta;

assert(numel(U_mat) == 2356);
assert(all(isfinite(U_mat)));
assert(issparse(A_mat));

mkdir(outDir);
output = fullfile(outDir, 'matlab_reference.mat');
save(output, 'A_mat', 'b_mat', 'theta_mat', ...
    'U_mat', 'sigma_mat', 'z_mat', '-v7');

fprintf('MATLAB DIAG EXPORT: PASS\n');
fprintf('A size: %d x %d, nnz: %d\n', ...
    size(A_mat,1), size(A_mat,2), nnz(A_mat));
fprintf('b size: %d x %d\n', size(b_mat,1), size(b_mat,2));
fprintf('U size: %d\n', numel(U_mat));
fprintf('OUTPUT: %s\n', output);

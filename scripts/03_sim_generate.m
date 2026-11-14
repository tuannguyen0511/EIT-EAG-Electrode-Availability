% EIT_EAG - S03a/S03b forward simulation, generator V1.
% Only vendor MATLAB code is added to the MATLAB path.
% Never accesses sealed EvaluationData.
%
% Usage:
%   EAG_SIM_MODE=pilot matlab -batch "run('03_scripts/03_sim_generate.m')"
%   EAG_SIM_MODE=full  matlab -batch "run('03_scripts/03_sim_generate.m')"
%
% Full mode must be launched only after S03a HARD checks PASS.

repo = fileparts(fileparts(mfilename('fullpath')));
vendorDir = fullfile(repo, '03_scripts', 'ktc_vendor_matlab');
meshFile = fullfile(vendorDir, 'Mesh_dense.mat');
refFile = fullfile(repo, '01_data_real', 'REAL03_KTC2023', ...
    'Codes_Python', 'Codes_Python', 'TrainingData', 'ref.mat');

assert(isfile(meshFile), 'HARD: Mesh_dense.mat missing');
assert(isfile(refFile), 'HARD: training ref.mat missing');
assert(~contains(lower(meshFile), 'evaluationdata'));
assert(~contains(lower(refFile), 'evaluationdata'));

mode = getenv('EAG_SIM_MODE');
if isempty(mode)
    mode = 'pilot';
end

switch mode
    case 'pilot'
        seeds = 1:50;
        outDir = fullfile(repo, '02_data_sim', 'SIM_KTC32_PILOT50');
    case 'full'
        seeds = 1001:7000;
        outDir = fullfile(repo, '02_data_sim', 'SIM_KTC32_V1');
    otherwise
        error('HARD: Unknown EAG_SIM_MODE: %s', mode);
end

% Abort if output already exists. No overwriting or silent resumption.
assert(~exist(outDir, 'dir'), ...
    'HARD: output directory already exists: %s', outDir);

addpath(vendorDir);

meshData = load(meshFile, 'Mesh2');
refData = load(refFile, 'Injref', 'Mpat');
Mesh2 = meshData.Mesh2;
Injref = refData.Injref;
Mpat = refData.Mpat;

assert(isequal(size(Injref), [32, 76]));
assert(isequal(size(Mpat), [32, 31]));
assert(size(Mesh2.g, 2) == 2);

nNodes = size(Mesh2.g, 1);
z = 1e-6 * ones(32, 1);
fwd = EITFEM([], Mesh2, Injref, Mpat, true(2356,1), 1e-9);

% Reference solve exactly once.
fprintf('Computing homogeneous reference on dense mesh...\n');
refTimer = tic;
refSolution = fwd.SolveForward(0.745 * ones(nNodes,1), z);
Uref = extractVoltage(fwd, refSolution);
referenceElapsed = toc(refTimer);
assert(numel(Uref) == 2356 && all(isfinite(Uref)));

mkdir(outDir);
fprintf('Mode=%s, samples=%d, output=%s\n', ...
    mode, numel(seeds), outDir);
fprintf('MATLAB=%s, nodes=%d, reference_s=%.6f\n', ...
    version, nNodes, referenceElapsed);

totalTimer = tic;
elapsedAll = zeros(numel(seeds),1);
objectCounts = zeros(numel(seeds),1);

for ii = 1:numel(seeds)
    sampleTimer = tic;
    seed = seeds(ii);
    rng(seed, 'twister');

    params = generatePhantom();
    [sigma_nodal, gt] = rasterAndNodes(Mesh2.g, params);

    solution = fwd.SolveForward(sigma_nodal, z);
    U = extractVoltage(fwd, solution);

    assert(isequal(size(U), [2356,1]), ...
        'HARD: U is not 2356x1, seed=%d', seed);
    assert(all(isfinite(U)) && all(isfinite(sigma_nodal)), ...
        'HARD: non-finite values, seed=%d', seed);
    assert(isequal(size(gt), [256,256]), ...
        'HARD: GT shape mismatch');
    assert(all(ismember(unique(gt), uint8([0,1,2]))), ...
        'HARD: GT class mismatch');

    elapsed_s = toc(sampleTimer);
    elapsedAll(ii) = elapsed_s;
    objectCounts(ii) = numel(params);

    file = fullfile(outDir, sprintf('sample_%06d.mat', ii));
    assert(~isfile(file), 'HARD: sample already exists');
    save(file, 'U', 'Uref', 'gt', 'params', ...
        'seed', 'sigma_nodal', 'elapsed_s', '-v7');

    if mod(ii,10)==0 || ii==1
        fprintf('%s sample=%d/%d seed=%d objects=%d elapsed=%.3fs\n', ...
            mode, ii, numel(seeds), seed, ...
            numel(params), elapsed_s);
    end
end

T = table((1:numel(seeds))', seeds', elapsedAll, objectCounts, ...
    'VariableNames', {'id','seed','elapsed_s','n_objects'});
writetable(T, fullfile(outDir, 'generation_times.csv'));

totalWall = toc(totalTimer);
fprintf('GENERATION COMPLETE: mode=%s count=%d wall_s=%.3f\n', ...
    mode, numel(seeds), totalWall);
fprintf('MEAN_SAMPLE_S=%.6f\n', mean(elapsedAll));
fprintf('ESTIMATED_6000_SEQUENTIAL_HOURS=%.6f\n', ...
    6000 * mean(elapsedAll) / 3600);

function U = extractVoltage(fwd, solution)
    if ~isempty(fwd.Umeas)
        raw = fwd.Umeas;
    elseif isnumeric(solution)
        raw = solution;
    elseif isstruct(solution) && isfield(solution, 'Umeas')
        raw = solution.Umeas;
    else
        error('HARD: Cannot extract vendor forward voltages');
    end
    U = double(raw(:));  % MATLAB column-major: injection-major.
    assert(numel(U)==2356, ...
        'HARD: forward output has %d rather than 2356 values', numel(U));
end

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

function [sigma_nodal, gt] = rasterAndNodes(g, shapes)
    R = 0.115;
    coords = -R + ((0:255)+0.5)*(2*R/256);
    rowsY = R - ((0:255)+0.5)*(2*R/256);
    [X,Y] = meshgrid(coords, rowsY);

    sigma_nodal = 0.745*ones(size(g,1),1);
    gt = zeros(256,256,'uint8');

    for j = 1:numel(shapes)
        p = shapes(j);
        insideNodes = insideShape(g(:,1), g(:,2), p);
        insidePixels = insideShape(X, Y, p);
        sigma_nodal(insideNodes) = p.sigma;
        gt(insidePixels) = uint8(p.class_id);
    end
end

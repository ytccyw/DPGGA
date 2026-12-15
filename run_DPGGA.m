function result = run_DPGGA()

rootDir = fileparts(mfilename('fullpath'));
originalPath = path;
restorePath = onCleanup(@() path(originalPath));
addpath(fullfile(rootDir, 'functions'));
dataDir = fullfile(rootDir, 'datasets');
hsi = load(fullfile(dataDir, 'HSI.mat'), 'HSI');
lidar = load(fullfile(dataDir, 'LiDAR.mat'), 'LiDAR');
[nRows, nCols, ~] = size(hsi.HSI);
nPixels = nRows * nCols;

views = {mapminmax(reshape(hsi.HSI, nPixels, [])')', ...
         mapminmax(reshape(lidar.LiDAR, nPixels, [])')'};
[x, y] = meshgrid(1:nCols, 1:nRows);
positions = mapminmax([x(:), y(:)]')';

nClasses = 11;
opts = struct('smooth', 0, 'pca_d', 10, 'view_w', [1, 3], ...
              'k', 80, 'alpha', 0.5, 'mpw', 0.8, 'mepw', 0.1, ...
              'vw', 7, 'alpha_vote', 0.5);
labels = DPGGA(views, positions, nRows, nCols, nClasses, opts);

reference = load(fullfile(dataDir, 'gt.mat'), 'gt');
labeled = reference.gt(:) > 0;
evaluation = evaluate_results_clustering(double(reference.gt(labeled)), labels(labeled));
m = 100 * evaluation.metric;
scores = struct('OA', m(1), 'AA', 100 * mean(evaluation.p_acc), ...
                'Kappa', m(2), 'NMI', m(3), 'Purity', m(4), 'ARI', m(5));
fprintf('MUUFL Gulfport (%%)\n');
disp(struct2table(scores));
if nargout > 0
    result = struct('clusterMap', reshape(labels, nRows, nCols), 'scores', scores);
end
end

function [CL_vec, aux] = DPGGA(modal_data, pos, nRow, nCol, Target_NC, opts)

if ~isfield(opts,'smooth'), opts.smooth = 0; end
if ~isfield(opts,'pca_d'),  opts.pca_d  = 10; end
if ~isfield(opts,'view_w'), opts.view_w = ones(1,numel(modal_data)); end
if ~isfield(opts,'k'),      opts.k = 80; end
if ~isfield(opts,'mpw'),    opts.mpw = 1.0; end
if ~isfield(opts,'mepw'),   opts.mepw = 0.1; end
if ~isfield(opts,'vw'),     opts.vw = 7; end
if ~isfield(opts,'alpha_vote'), opts.alpha_vote = 0.5; end
if ~isfield(opts,'alpha'), opts.alpha = 0.5; end

V = numel(modal_data);
N = nRow*nCol;

X1 = modal_data{1};
X1_sm = feature_smoothing(X1, nRow, nCol, opts.smooth);
[~, S1] = pca(X1_sm, 'NumComponents', min(opts.pca_d, size(X1_sm,2)));

X_cat = opts.view_w(1) * S1;
for v = 2:V
    X_cat = [X_cat, opts.view_w(v) * modal_data{v}];
end
X_struct = [X_cat, opts.mpw * pos];

alloc_opts = struct('alpha', opts.alpha);
[proto_assign, Num_Proto] = gradient_guided_allocation(X_struct, opts.k, alloc_opts);

proto_F = zeros(Num_Proto, size(X_cat,2));
proto_P  = zeros(Num_Proto, 2);
for c = 1:Num_Proto
    mask = (proto_assign == c);
    proto_F(c,:) = median(X_cat(mask,:), 1);
    proto_P(c,:)  = mean(pos(mask,:), 1);
end

pixel_capacity = accumarray(proto_assign, 1, [Num_Proto 1]);
conf_prior   = 1 ./ (pixel_capacity.^opts.alpha_vote + eps);

X_merge = [proto_F, opts.mepw * proto_P];
Tree_Z = linkage(pdist(X_merge, 'euclidean'), 'ward');
Global_C = cluster(Tree_Z, 'maxclust', Target_NC);
CL_merged = Global_C(proto_assign);

if opts.vw > 1
    lab2D  = reshape(CL_merged, nRow, nCol);
    unit2D = reshape(proto_assign, nRow, nCol);
    lab2D_v = structure_guided_voting(lab2D, unit2D, conf_prior, opts.vw, Target_NC);
    CL_vec = lab2D_v(:);
else
    CL_vec = CL_merged;
end

if nargout > 1
    aux = struct('proto_assign',proto_assign, 'Num_Proto',Num_Proto, 'Global_C',Global_C, ...
                 'conf_prior',conf_prior, 'proto_P',proto_P);
else
    aux = [];
end
end

function X_out = feature_smoothing(X_in, r, c, w)
    if w <= 1, X_out = X_in; return; end
    [~, D] = size(X_in);
    X_out = zeros(r*c, D);
    h = fspecial('average', w);
    for i = 1:D
        band = reshape(X_in(:,i), r, c);
        smoothed = imfilter(band, h, 'replicate');
        X_out(:,i) = smoothed(:);
    end
end

function [unit_assign, Num_Proto] = gradient_guided_allocation(data, k, opts)
    if ~isfield(opts,'alpha'), opts.alpha = 0.5; end
    [N_pts, ~] = size(data);
    k = min(k, N_pts-1);
    Kq = k + 1;

    try
        [knn_idx, knn_D] = knnsearch(data, data, 'K', Kq, 'NSMethod', 'kdtree');
    catch
        [knn_idx, knn_D] = knnsearch(data, data, 'K', Kq, 'NSMethod', 'exhaustive');
    end

    nonself_mask = knn_idx ~= (1:N_pts)';
    nonself_rank = cumsum(nonself_mask, 2);
    take_mask = nonself_mask & nonself_rank <= k;
    if any(sum(take_mask, 2) ~= k)
        error('Fewer than k non-self neighbors were returned.');
    end
    idx_t = knn_idx';
    dist_t = knn_D';
    take_t = take_mask';
    neighbor_idx = reshape(idx_t(take_t), k, N_pts)';
    neighbor_D = reshape(dist_t(take_t), k, N_pts)';

    local_density = sum(exp(-neighbor_D).^2, 2)';
    [~, idx_descend] = sort(local_density, 'descend');

    alloc_ptr = zeros(1, N_pts);
    proto_roots = [];
    epsilon_safe = 1e-12;

    for ii = 1:N_pts
        curr_pt = idx_descend(ii);
        neighbors = neighbor_idx(curr_pt, :);
        dists = neighbor_D(curr_pt, :);

        mask_denser = local_density(neighbors) > local_density(curr_pt);
        denser_cands = neighbors(mask_denser);

        if ~isempty(denser_cands)
            rho_gain = (local_density(neighbors) - local_density(curr_pt)) ./ max(local_density(neighbors), epsilon_safe);
            dist_cost = dists ./ max(dists(end), epsilon_safe);

            rho_gain = rho_gain(mask_denser);
            dist_cost = dist_cost(mask_denser);

            if max(rho_gain)>min(rho_gain), rho_gain=(rho_gain-min(rho_gain))/(max(rho_gain)-min(rho_gain)); else, rho_gain=zeros(size(rho_gain)); end
            if max(dist_cost)>min(dist_cost), dist_cost=(dist_cost-min(dist_cost))/(max(dist_cost)-min(dist_cost)); else, dist_cost=zeros(size(dist_cost)); end

            grad_cost = opts.alpha * rho_gain + (1 - opts.alpha) * dist_cost;
            [~, best_cand_idx] = min(grad_cost);
            alloc_ptr(curr_pt) = denser_cands(best_cand_idx);
        else
            alloc_ptr(curr_pt) = 0;
            proto_roots = [proto_roots, curr_pt];
        end
    end

    Num_Proto = numel(proto_roots);
    struct_idx = -1 * ones(1, N_pts);
    struct_idx(proto_roots) = 1:Num_Proto;

    for ii = 1:N_pts
        curr_pt = idx_descend(ii);
        if struct_idx(curr_pt) == -1
            struct_idx(curr_pt) = struct_idx(alloc_ptr(curr_pt));
        end
    end

    unit_assign = zeros(N_pts,1);
    for p = 1:Num_Proto
        unit_assign(struct_idx == p) = p;
    end
end

function lab2D_v = structure_guided_voting(lab2D, unit2D, conf_prior, vw, C)
    if vw <= 1, lab2D_v = lab2D; return; end
    pad = floor(vw/2);
    labP = padarray(lab2D,  [pad pad], 'replicate', 'both');
    uniP = padarray(unit2D, [pad pad], 'replicate', 'both');
    L = im2col(labP, [vw vw], 'sliding');
    U = im2col(uniP, [vw vw], 'sliding');
    W = conf_prior(U);
    P = size(L,2);
    scores = zeros(C, P, 'single');
    for cls = 1:C
        mask = (L == cls);
        scores(cls,:) = sum(W .* single(mask), 1);
    end

    center_idx = ceil((vw^2)/2);
    center_label = L(center_idx, :);
    idx_linear = sub2ind([C, P], center_label, 1:P);
    scores(idx_linear) = scores(idx_linear) + 0.001;

    [~, labV] = max(scores, [], 1);
    lab2D_v = reshape(labV, size(lab2D));
end

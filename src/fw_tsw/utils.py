import torch
from power_spherical import PowerSpherical
from fast_pytorch_kmeans import KMeans as FastKMeans


def svd_orthogonalize(matrix):
    U, _, _ = torch.linalg.svd(matrix, full_matrices=False)
    return U


def calculate_geometric_median(X, tol=1e-7, max_iter=100, epsilon=1e-6):
    """Compute the geometric median (Fermat-Weber point) of a set of points via Weiszfeld's algorithm."""
    if not isinstance(X, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")
    device = X.device
    dtype = X.dtype
    if X.dim() != 2:
        raise ValueError(f"Input tensor X must be 2D, got {X.shape}")
    N, dim = X.shape
    if N == 0:
        return torch.full((dim,), float('nan'), device=device, dtype=dtype)
    if N == 1:
        return X[0].clone()

    y = torch.mean(X.to(torch.float32), dim=0)
    X_compute = X.to(torch.float32)

    for _ in range(max_iter):
        distances = torch.linalg.norm(X_compute - y.unsqueeze(0), dim=1)
        coincident_mask = distances < epsilon
        if torch.any(coincident_mask):
            coincident_idx = torch.where(coincident_mask)[0][0].item()
            point_j = X_compute[coincident_idx]
            other_indices = torch.arange(N, device=device) != coincident_idx
            if not torch.any(other_indices):
                return point_j.to(dtype)
            other_points = X_compute[other_indices]
            diff_vectors = point_j.unsqueeze(0) - other_points
            norms = torch.linalg.norm(diff_vectors, dim=1)
            valid_norms_mask = norms > epsilon
            if not torch.any(valid_norms_mask):
                return point_j.to(dtype)
            normalized_vectors = diff_vectors[valid_norms_mask] / norms[valid_norms_mask].unsqueeze(1)
            sum_normalized_vectors = torch.sum(normalized_vectors, dim=0)
            norm_sum_vectors = torch.linalg.norm(sum_normalized_vectors)
            if norm_sum_vectors <= 1.0 + epsilon:
                return point_j.to(dtype)

        weights = 1.0 / (distances + epsilon)
        sum_weights = torch.sum(weights)
        if sum_weights < epsilon:
            return y.to(dtype)
        weighted_sum = torch.sum(X_compute * weights.unsqueeze(1), dim=0)
        y_next = weighted_sum / sum_weights
        delta_change = torch.linalg.norm(y_next - y)
        y = y_next
        if delta_change < tol:
            return y.to(dtype)

    return y.to(dtype)


def generate_trees_frames(
    ntrees, nlines, d, mean=0.0, std=1.0, device='cuda',
    intercept_mode='gaussian', gen_mode='gaussian_raw',
    X=None, Y=None, kappa=None,
):
    """
    Generate tree systems (theta directions and root intercepts) for FW-TSW computation.

    Args:
        ntrees: Number of trees.
        nlines: Number of lines per tree.
        d: Dimension of the ambient space.
        mean: Mean for Gaussian root initialization.
        std: Standard deviation for Gaussian root initialization.
        device: Torch device.
        intercept_mode: 'gaussian' or 'geometric_median' (Fermat-Weber root placement).
        gen_mode: Line direction generation method:
            'gaussian_raw', 'gaussian_orthogonal', 'data_driven', 'cluster_data_driven'.
        X: Source distribution points (N, d). Required for data-driven modes.
        Y: Target distribution points (M, d). Required for data-driven modes.
        kappa: Concentration for PowerSpherical perturbation of data-driven directions.

    Returns:
        (theta, intercept): theta has shape (ntrees, nlines, d), intercept has shape (ntrees, 1, d).
    """
    assert gen_mode in [
        'gaussian_raw', 'gaussian_orthogonal', 'data_driven',
        'cluster_data_driven', 'cluster_data_driven_v2',
    ], f"Invalid gen_mode: {gen_mode}"
    assert intercept_mode in ['gaussian', 'geometric_median'], f"Invalid intercept_mode: {intercept_mode}"

    if gen_mode in ['data_driven', 'cluster_data_driven', 'cluster_data_driven_v2'] or intercept_mode == 'geometric_median':
        if X is None or Y is None:
            raise ValueError(f"X and Y required for mode='{gen_mode}' or intercept='geometric_median'")
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, device=device)
        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, device=device)
        X = X.to(device=device, dtype=torch.float32)
        Y = Y.to(device=device, dtype=torch.float32)
        N, d_x = X.shape
        M, d_y = Y.shape
        if d_x != d or d_y != d:
            raise ValueError(f"Dimension mismatch: d={d}, X={X.shape}, Y={Y.shape}")

    # --- Intercept (root placement) ---
    intercept = None
    if intercept_mode == 'gaussian':
        intercept = torch.randn(ntrees, 1, d, device=device, dtype=torch.float32) * std + mean
    elif intercept_mode == 'geometric_median':
        with torch.no_grad():
            median = calculate_geometric_median(torch.cat((X.detach(), Y.detach()), dim=0))
        if torch.isnan(median).any():
            intercept = torch.randn(ntrees, 1, d, device=device, dtype=torch.float32) * std + mean
        else:
            intercept = torch.randn(ntrees, 1, d, device=device, dtype=torch.float32) * std + median.reshape(1, 1, d).float()

    # --- Theta (line directions) ---
    theta = None
    if gen_mode == 'gaussian_raw':
        theta_init = torch.randn(ntrees, nlines, d, device=device, dtype=torch.float32)
        theta = theta_init / torch.linalg.norm(theta_init, dim=-1, keepdim=True).clamp(min=1e-12)

    elif gen_mode == 'gaussian_orthogonal':
        assert nlines <= d, "nlines must be <= d for gaussian_orthogonal"
        theta_init = torch.randn(ntrees, d, nlines, device=device, dtype=torch.float32)
        theta_ortho = svd_orthogonalize(theta_init)
        theta = theta_ortho.transpose(-2, -1)

    elif gen_mode == 'data_driven':
        L = ntrees * nlines
        with torch.no_grad():
            idx_X = torch.randint(0, N, (L,), device=device)
            idx_Y = torch.randint(0, M, (L,), device=device)
            theta = X.detach()[idx_X] - Y.detach()[idx_Y]
            theta_norm = torch.linalg.norm(theta, dim=-1, keepdim=True)
            valid_mask = (theta_norm > 1e-9).squeeze(-1)
            num_invalid = L - valid_mask.sum()
            if num_invalid > 0:
                replacements = torch.randn(num_invalid, d, device=device, dtype=theta.dtype)
                replacements = replacements / torch.linalg.norm(replacements, dim=-1, keepdim=True).clamp(min=1e-12)
                theta[~valid_mask] = replacements
            theta = theta / torch.linalg.norm(theta, dim=-1, keepdim=True).clamp(min=1e-12)
            if kappa is not None and kappa > 0:
                ps = PowerSpherical(loc=theta, scale=torch.full((L,), kappa, device=device, dtype=theta.dtype))
                theta = ps.rsample()
            theta = theta.view(ntrees, nlines, d)

    elif gen_mode == 'cluster_data_driven':
        theta = _cluster_data_driven(ntrees, nlines, d, N, M, X, Y, kappa, device)

    elif gen_mode == 'cluster_data_driven_v2':
        theta = _cluster_data_driven_v2(ntrees, nlines, d, N, M, X, Y, kappa, device)

    else:
        raise ValueError(f"Unknown gen_mode: {gen_mode}")

    if theta is None:
        raise RuntimeError(f"Theta generation failed for mode {gen_mode}")
    if theta.shape != (ntrees, nlines, d):
        raise RuntimeError(f"Theta shape: {theta.shape} != {(ntrees, nlines, d)}")
    if intercept is None:
        raise RuntimeError("Intercept generation failed.")

    return theta.float(), intercept.float()


def _cluster_data_driven(ntrees, nlines, d, N, M, X, Y, kappa, device):
    if N < 1 or M < 1:
        raise ValueError("Cannot perform clustering with empty X or Y.")

    all_thetas = torch.zeros(ntrees, nlines, d, device=device, dtype=torch.float32)

    with torch.no_grad():
        X_det = X.detach()
        Y_det = Y.detach()
        XY = torch.cat((X_det, Y_det), dim=0).float()

        kmeans = FastKMeans(n_clusters=nlines, max_iter=nlines * 10, verbose=0, mode='euclidean')
        labels = kmeans.fit_predict(XY)
        labels_X = labels[:N]
        labels_Y = labels[N:]
        counts_X = torch.bincount(labels_X, minlength=nlines)
        counts_Y = torch.bincount(labels_Y, minlength=nlines)

        indices_X_per_cluster = [torch.where(labels_X == i)[0] for i in range(nlines)]
        indices_Y_per_cluster = [torch.where(labels_Y == i)[0] for i in range(nlines)]

        for c in range(nlines):
            if counts_X[c] > 0 and counts_Y[c] > 0:
                indices_c_X = indices_X_per_cluster[c]
                indices_c_Y = indices_Y_per_cluster[c]
                sampled_idx_X = indices_c_X[torch.randint(len(indices_c_X), (ntrees,), device=device)]
                sampled_idx_Y = indices_c_Y[torch.randint(len(indices_c_Y), (ntrees,), device=device)]
                theta_c = X_det[sampled_idx_X] - Y_det[sampled_idx_Y]

                theta_c_norm = torch.linalg.norm(theta_c, dim=-1, keepdim=True)
                valid_mask_c = (theta_c_norm > 1e-9).squeeze(-1)
                num_invalid_c = ntrees - valid_mask_c.sum()
                if num_invalid_c > 0:
                    replacements = torch.randn(num_invalid_c, d, device=device, dtype=theta_c.dtype)
                    replacements = replacements / torch.linalg.norm(replacements, dim=-1, keepdim=True).clamp(min=1e-12)
                    theta_c[~valid_mask_c] = replacements

                theta_c = theta_c / torch.linalg.norm(theta_c, dim=-1, keepdim=True).clamp(min=1e-12)
                if kappa is not None and kappa > 0:
                    ps = PowerSpherical(loc=theta_c, scale=torch.full((ntrees,), kappa, device=device, dtype=theta_c.dtype))
                    theta_c = ps.rsample()
                all_thetas[:, c, :] = theta_c
            else:
                theta_c_gauss = torch.randn(ntrees, d, device=device, dtype=torch.float32)
                theta_c_gauss = theta_c_gauss / torch.linalg.norm(theta_c_gauss, dim=-1, keepdim=True).clamp(min=1e-12)
                all_thetas[:, c, :] = theta_c_gauss

    return all_thetas


def _cluster_data_driven_v2(ntrees, nlines, d, N, M, X, Y, kappa, device):
    with torch.no_grad():
        X_det = X.detach()
        Y_det = Y.detach()
        XY = torch.cat((X_det, Y_det), dim=0).float()

        kmeans = FastKMeans(n_clusters=nlines, max_iter=nlines * 10, verbose=0, mode='euclidean')
        labels = kmeans.fit_predict(XY)
        labels_X, labels_Y = labels[:N], labels[N:]

        idx_X = [torch.where(labels_X == c)[0] for c in range(nlines)]
        idx_Y = [torch.where(labels_Y == c)[0] for c in range(nlines)]
        has_X = torch.tensor([len(ix) > 0 for ix in idx_X], device=device)
        has_Y = torch.tensor([len(iy) > 0 for iy in idx_Y], device=device)

        x_idx_mat = torch.empty(nlines, ntrees, dtype=torch.long, device=device)
        for c in range(nlines):
            if has_X[c]:
                choices = idx_X[c]
                x_idx_mat[c] = choices[torch.randint(len(choices), (ntrees,), device=device)]
            else:
                x_idx_mat[c].fill_(-1)

        valid_Y_clusters = [
            torch.nonzero(has_Y & (torch.arange(nlines, device=device) != c)).squeeze(1)
            for c in range(nlines)
        ]
        y_cluster_mat = torch.empty_like(x_idx_mat)
        for c in range(nlines):
            if len(valid_Y_clusters[c]) > 0:
                y_cluster_mat[c] = valid_Y_clusters[c][torch.randint(len(valid_Y_clusters[c]), (ntrees,), device=device)]
            else:
                y_cluster_mat[c].fill_(c)

        y_idx_mat = torch.empty_like(x_idx_mat)
        for c in range(nlines):
            for_y = y_cluster_mat[c]
            bank = torch.cat(idx_Y, dim=0) if any(has_Y) else torch.tensor([], device=device)
            offsets = torch.cumsum(torch.tensor([0] + [len(v) for v in idx_Y[:-1]], device=device), dim=0)
            len_per_cluster = torch.tensor([len(v) for v in idx_Y], device=device)
            rand_in_cluster = torch.rand(ntrees, device=device) * len_per_cluster.gather(0, for_y).clamp(min=1)
            rand_in_cluster = rand_in_cluster.long()
            y_idx_mat[c] = bank[offsets.gather(0, for_y) + rand_in_cluster]

        y_idx_mat.masked_fill_(y_idx_mat < 0, 0)

        X_sel = X_det[x_idx_mat.clamp(min=0)]
        Y_sel = Y_det[y_idx_mat.clamp(min=0)]
        theta = X_sel - Y_sel

        empty_mask = (x_idx_mat < 0) | (y_idx_mat < 0)
        if empty_mask.any():
            num_empty = empty_mask.sum().item()
            theta[empty_mask] = torch.randn(num_empty, d, device=device, dtype=torch.float32)

        theta = theta.permute(1, 0, 2)
        norms = torch.linalg.norm(theta, dim=-1, keepdim=True)
        bad = norms < 1e-9
        if bad.any():
            repl = torch.randn(bad.sum(), d, device=device)
            repl = repl / torch.linalg.norm(repl, dim=-1, keepdim=True).clamp(min=1e-12)
            theta[bad] = repl
            norms[bad] = torch.linalg.norm(theta[bad], dim=-1, keepdim=True)
        theta = theta / norms.clamp(min=1e-12)

        if kappa is not None and kappa > 0:
            flat = theta.reshape(-1, d)
            ps = PowerSpherical(
                loc=flat,
                scale=torch.full((flat.shape[0],), kappa, device=device, dtype=flat.dtype),
            )
            theta = ps.rsample().view(ntrees, nlines, d)

    return theta

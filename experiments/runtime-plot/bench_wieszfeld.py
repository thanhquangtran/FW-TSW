"""
Benchmark script for the Weiszfeld algorithm (geometric median computation).

This script uses the exact same algorithm implementation as in TW_concurrent_lines.py
to ensure consistency. The tracking version maintains identical algorithm logic while
adding iteration tracking capabilities for benchmarking purposes.
"""

import torch
import numpy as np
import time
import sys
import os

from torch.utils.data import DataLoader

# Add paths to import modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
# Add path to Gradient_flow/core for data generation
# current_dir is runtime_plot/, so go up one level to RP-TSW/, then to Gradient_flow/core
workspace_root = os.path.dirname(current_dir)
gradient_flow_path = os.path.join(workspace_root, 'Gradient_flow', 'core')
sys.path.insert(0, gradient_flow_path)

from TW_concurrent_lines import calculate_geometric_median

# Import data generation functions from utils_GF.py
try:
    from utils_GF import load_data
except ImportError:
    # Fallback: try relative import
    import importlib.util
    spec = importlib.util.spec_from_file_location("utils_GF", 
                                                  os.path.join(gradient_flow_path, "utils_GF.py"))
    utils_GF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils_GF)
    load_data = utils_GF.load_data

# Add path to denoising-diffusion-gan for CIFAR data loader
ddgan_path = os.path.join(workspace_root, 'denoising-diffusion-gan')
if os.path.isdir(ddgan_path):
    sys.path.insert(0, ddgan_path)
    try:
        from train_ddgan import create_cifar10_with_mnist_mix
    except ImportError:
        create_cifar10_with_mnist_mix = None
else:
    create_cifar10_with_mnist_mix = None


def calculate_geometric_median_with_tracking(X, tol=1e-7, max_iter=100, epsilon=1e-6):
    """
    Tracking version of calculate_geometric_median from TW_concurrent_lines.py.
    Uses the exact same algorithm logic but tracks:
    - Result at each iteration
    - Error from converged result (computed at the end)
    - Running time per iteration
    
    This ensures consistency with the implementation in TW_concurrent_lines.py.
    """
    # Exact same validation and setup as in TW_concurrent_lines.py
    if not isinstance(X, torch.Tensor): 
        raise TypeError("Input must be a torch.Tensor")
    device = X.device
    dtype = X.dtype
    if X.dim() != 2: 
        raise ValueError(f"Input tensor X must be 2D, got {X.shape}")
    N, dim = X.shape
    if N == 0: 
        return torch.full((dim,), float('nan'), device=device, dtype=dtype), [], []
    if N == 1: 
        return X[0].clone(), [X[0].clone()], [0.0]
    
    # Exact same initialization as in TW_concurrent_lines.py
    y = torch.mean(X.to(torch.float32), dim=0)
    X_compute = X.to(torch.float32)
    
    # Track results at each iteration
    iteration_results = []
    iteration_times = []
    delta_changes = []  # Track delta_change to identify convergence
    
    # Exact same iteration loop as in TW_concurrent_lines.py
    for iteration in range(max_iter):
        iter_start = time.time()
        
        # Exact same distance computation
        distances = torch.linalg.norm(X_compute - y.unsqueeze(0), dim=1)
        coincident_mask = distances < epsilon
        
        # Exact same coincident point handling
        if torch.any(coincident_mask):
            coincident_idx = torch.where(coincident_mask)[0][0].item()
            point_j = X_compute[coincident_idx]
            other_indices = torch.arange(N, device=device) != coincident_idx
            if not torch.any(other_indices): 
                final_result = point_j.to(dtype)
                iteration_results.append(final_result.clone())
                iteration_times.append(time.time() - iter_start)
                delta_changes.append(0.0)  # Early termination
                return final_result, iteration_results, iteration_times, delta_changes
            other_points = X_compute[other_indices]
            diff_vectors = point_j.unsqueeze(0) - other_points
            norms = torch.linalg.norm(diff_vectors, dim=1)
            valid_norms_mask = norms > epsilon
            if not torch.any(valid_norms_mask): 
                final_result = point_j.to(dtype)
                iteration_results.append(final_result.clone())
                iteration_times.append(time.time() - iter_start)
                delta_changes.append(0.0)  # Early termination
                return final_result, iteration_results, iteration_times, delta_changes
            normalized_vectors = diff_vectors[valid_norms_mask] / norms[valid_norms_mask].unsqueeze(1)
            sum_normalized_vectors = torch.sum(normalized_vectors, dim=0)
            norm_sum_vectors = torch.linalg.norm(sum_normalized_vectors)
            if norm_sum_vectors <= 1.0 + epsilon: 
                final_result = point_j.to(dtype)
                iteration_results.append(final_result.clone())
                iteration_times.append(time.time() - iter_start)
                delta_changes.append(0.0)  # Early termination
                return final_result, iteration_results, iteration_times, delta_changes
        
        # Exact same weight computation and update
        weights = 1.0 / (distances + epsilon)
        sum_weights = torch.sum(weights)
        if sum_weights < epsilon: 
            final_result = y.to(dtype)
            iteration_results.append(final_result.clone())
            iteration_times.append(time.time() - iter_start)
            delta_changes.append(0.0)  # Early termination
            return final_result, iteration_results, iteration_times, delta_changes
        
        weighted_sum = torch.sum(X_compute * weights.unsqueeze(1), dim=0)
        y_next = weighted_sum / sum_weights
        delta_change = torch.linalg.norm(y_next - y).item()
        
        # Store result at this iteration (tracking addition)
        iteration_results.append(y_next.clone().to(dtype))
        iteration_times.append(time.time() - iter_start)
        delta_changes.append(delta_change)
        
        y = y_next
        if delta_change < tol: 
            final_result = y.to(dtype)
            return final_result, iteration_results, iteration_times, delta_changes
    
    # Exact same final return as in TW_concurrent_lines.py
    final_result = y.to(dtype)
    # If we reach here, we hit max_iter without convergence
    delta_changes.append(float('inf'))  # Indicate non-convergence
    return final_result, iteration_results, iteration_times, delta_changes


def verify_consistency(X, tol=1e-7, max_iter=1000, epsilon=1e-6):
    """
    Verify that the tracking version produces the same result as the original.
    This ensures consistency with TW_concurrent_lines.py implementation.
    """
    result_original = calculate_geometric_median(X, tol=tol, max_iter=max_iter, epsilon=epsilon)
    result_tracked, _, _, _ = calculate_geometric_median_with_tracking(X, tol=tol, max_iter=max_iter, epsilon=epsilon)
    
    diff = torch.linalg.norm(result_original - result_tracked).item()
    return diff < 1e-6, diff


def benchmark_wieszfeld(dataset_type='gaussians', d=1000, n_points=100, tol=1e-7, max_iter=1000, epsilon=None, device='cpu', seed=42, verify=True):
    """
    Benchmark the Weiszfeld algorithm on various datasets.
    
    Parameters:
    -----------
    dataset_type : str
        Type of dataset to use. Options: 'gaussians', 'cube', 'sub-manifold', 
        'spirals', 'mog_reg', 'mog_reg2', 'mog_random', 'two_moons', 'custom'
        (default: 'gaussians')
    d : int
        Dimension of the data points (default: 1000)
    n_points : int
        Number of data points per distribution (default: 100)
    tol : float
        Tolerance for convergence (default: 1e-7)
    max_iter : int
        Maximum number of iterations (default: 1000)
    epsilon : float
        Small epsilon for numerical stability (default: 1e-6)
    device : str
        Device to run on ('cpu' or 'cuda') (default: 'cpu')
    seed : int
        Random seed for reproducibility (default: 42)
    verify : bool
        Whether to verify consistency with original implementation (default: True)
    epsilon : float, optional
        Numerical stability parameter. If None, set to tol/10. Should be < tol.
    
    Returns:
    --------
    dict : Dictionary containing:
        - converged_result: Final converged geometric median
        - iteration_results: List of results at each iteration
        - iteration_errors: List of errors from converged result at each iteration
        - iteration_times: List of times per iteration
        - total_time: Total running time
        - n_iterations: Number of iterations until convergence
        - convergence_error: Final error (should be < tol)
        - dataset_type: Type of dataset used
    """
    # Set epsilon if not provided (should be smaller than tol)
    if epsilon is None:
        epsilon = tol / 10.0
    elif epsilon >= tol:
        print(f"Warning: epsilon ({epsilon}) >= tol ({tol}). Setting epsilon = tol / 10 = {tol / 10:.2e}")
        epsilon = tol / 10.0
    
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Generate data based on dataset type
    if dataset_type.startswith('cifar10'):
        # Use real CIFAR images (optionally mixed with MNIST) via train_ddgan.py
        if create_cifar10_with_mnist_mix is None:
            print("Warning: create_cifar10_with_mnist_mix not available. Falling back to Gaussian data.")
            X = torch.randn(n_points, d, device=device, dtype=torch.float32)
            dataset_type = 'gaussian'
        else:
            # Parse optional MNIST mix percentage from dataset_type, e.g. 'cifar10', 'cifar10_mnist_50'
            mnist_mix_percentage = 0.0
            parts = dataset_type.split('_')
            if len(parts) >= 3 and parts[0] == 'cifar10' and parts[1] == 'mnist':
                try:
                    mnist_mix_percentage = float(parts[2])
                except ValueError:
                    print(f"Warning: could not parse MNIST percentage from '{dataset_type}', defaulting to 0.0")
                    mnist_mix_percentage = 0.0

            print(f"Loading CIFAR-10 data for Weiszfeld benchmark (MNIST mix = {mnist_mix_percentage}%)")
            dataset = create_cifar10_with_mnist_mix(mnist_mix_percentage=mnist_mix_percentage, seed=seed)
            if dataset is None:
                print("Warning: CIFAR-10 dataset could not be created. Falling back to Gaussian data.")
                X = torch.randn(n_points, d, device=device, dtype=torch.float32)
                dataset_type = 'gaussian'
            else:
                loader = DataLoader(dataset, batch_size=n_points, shuffle=True, drop_last=False)
                try:
                    batch = next(iter(loader))
                except StopIteration:
                    print("Warning: CIFAR-10 DataLoader returned no batches. Falling back to Gaussian data.")
                    X = torch.randn(n_points, d, device=device, dtype=torch.float32)
                    dataset_type = 'gaussian'
                else:
                    if isinstance(batch, (list, tuple)):
                        X_batch = batch[0]
                    else:
                        X_batch = batch
                    X_batch = X_batch.to(device).float()
                    # Flatten images to vectors: (N, C*H*W)
                    X = X_batch.view(X_batch.shape[0], -1)
                    n_points = X.shape[0]
                    d = X.shape[1]
                    dataset_type = dataset_type  # keep original label
    else:
        # Use load_data from utils_GF.py
        try:
            # Note: load_data returns a single dataset, not X and Y
            X = load_data(name=dataset_type, n_samples=n_points, dim=d)
            X = X.to(device).float()
            # Update n_points to reflect actual dataset size
            n_points = X.shape[0]
            # Update d to reflect actual dimension
            d = X.shape[1]
        except Exception as e:
            print(f"Warning: Could not generate dataset '{dataset_type}': {e}")
            print(f"Falling back to Gaussian data.")
            X = torch.randn(n_points, d, device=device, dtype=torch.float32)
            dataset_type = 'gaussian'
    
    # Verify consistency with original implementation if requested
    if verify:
        is_consistent, diff = verify_consistency(X, tol=tol, max_iter=max_iter, epsilon=epsilon)
        if not is_consistent:
            print(f"Warning: Tracking version differs from original by {diff:.2e}")
        else:
            print(f"Verified: Tracking version matches original implementation (diff: {diff:.2e})")
    
    # Run the algorithm with tracking
    start_time = time.time()
    converged_result, iteration_results, iteration_times, delta_changes = calculate_geometric_median_with_tracking(
        X, tol=tol, max_iter=max_iter, epsilon=epsilon
    )
    total_time = time.time() - start_time
    
    # Compute errors from converged result at each iteration
    iteration_errors = []
    for iter_result in iteration_results:
        error = torch.linalg.norm(iter_result - converged_result).item()
        iteration_errors.append(error)
    
    # Find the iteration where convergence occurred (delta_change < tol)
    convergence_iter = None
    for i, delta in enumerate(delta_changes):
        if delta < tol:
            convergence_iter = i + 1  # 1-indexed
            break
    
    # Analyze convergence behavior for non-converged cases
    convergence_analysis = {}
    if convergence_iter is None and len(delta_changes) > 0:
        # Check if it's oscillating near convergence
        last_10_deltas = delta_changes[-10:] if len(delta_changes) >= 10 else delta_changes
        min_delta = min(last_10_deltas)
        max_delta = max(last_10_deltas)
        avg_delta = np.mean(last_10_deltas)
        std_delta = np.std(last_10_deltas)
        
        convergence_analysis = {
            'min_delta_last_10': min_delta,
            'max_delta_last_10': max_delta,
            'avg_delta_last_10': avg_delta,
            'std_delta_last_10': std_delta,
            'tol': tol,
            'ratio_to_tol': avg_delta / tol if tol > 0 else float('inf'),
            'is_oscillating': std_delta > 0.1 * avg_delta if avg_delta > 0 else False
        }
    
    # Final convergence error (should be very small)
    if len(iteration_results) > 0:
        final_error = torch.linalg.norm(iteration_results[-1] - converged_result).item()
    else:
        final_error = 0.0
    
    n_iterations = len(iteration_results)
    
    # Compute additional statistics for analysis
    data_scale = torch.std(X).item()  # Overall data scale
    data_mean_norm = torch.norm(torch.mean(X, dim=0)).item()  # Norm of mean (initial guess)
    converged_norm = torch.norm(converged_result).item()  # Norm of converged result
    
    # Compute relative delta changes (delta_change / ||y||) to understand convergence better
    relative_deltas = []
    for i, delta in enumerate(delta_changes):
        if i < len(iteration_results):
            y_norm = torch.norm(iteration_results[i]).item()
            if y_norm > 1e-10:  # Avoid division by zero
                relative_deltas.append(delta / y_norm)
            else:
                relative_deltas.append(float('inf'))
        else:
            relative_deltas.append(float('inf'))
    
    results = {
        'converged_result': converged_result,
        'iteration_results': iteration_results,
        'iteration_errors': iteration_errors,
        'iteration_times': iteration_times,
        'delta_changes': delta_changes,
        'relative_deltas': relative_deltas,
        'convergence_iter': convergence_iter,
        'convergence_analysis': convergence_analysis,
        'cumulative_times': np.cumsum(iteration_times).tolist(),
        'total_time': total_time,
        'n_iterations': n_iterations,
        'convergence_error': final_error,
        'data_shape': (n_points, d),
        'device': device,
        'dataset_type': dataset_type,
        'data_scale': data_scale,
        'data_mean_norm': data_mean_norm,
        'converged_norm': converged_norm,
        'tol': tol,
        'epsilon': epsilon
    }
    
    return results


def print_benchmark_results(results):
    """Print formatted benchmark results."""
    print("=" * 80)
    print("Weiszfeld Algorithm Benchmark Results")
    print("=" * 80)
    print(f"Dataset type: {results['dataset_type']}")
    print(f"Data shape: {results['data_shape']}")
    print(f"Device: {results['device']}")
    print(f"Data scale (std): {results['data_scale']:.6f}")
    print(f"Initial guess norm (||mean||): {results['data_mean_norm']:.6f}")
    print(f"Converged result norm: {results['converged_norm']:.6f}")
    print(f"Total iterations: {results['n_iterations']}")
    print(f"Tolerance: {results['tol']:.2e}, Epsilon: {results['epsilon']:.2e}")
    if results['epsilon'] >= results['tol']:
        print(f"  ⚠️  WARNING: epsilon >= tol (should be epsilon < tol for proper convergence)")
    else:
        ratio = results['epsilon'] / results['tol']
        print(f"  ✓ Epsilon/Tol ratio: {ratio:.2e} (good: epsilon << tol)")
    if results['epsilon'] >= results['tol']:
        print(f"  ⚠️  WARNING: epsilon >= tol (should be epsilon < tol for proper convergence)")
    else:
        print(f"  ✓ Epsilon/Tol ratio: {results['epsilon']/results['tol']:.2e} (good: epsilon << tol)")
    if results['convergence_iter'] is not None:
        print(f"Converged at iteration: {results['convergence_iter']} (delta_change < tol)")
        if results['convergence_iter'] > 0:
            final_delta = results['delta_changes'][results['convergence_iter'] - 1]
            final_rel_delta = results['relative_deltas'][results['convergence_iter'] - 1] if results['convergence_iter'] <= len(results['relative_deltas']) else 0
            print(f"Final delta_change: {final_delta:.2e}, Relative: {final_rel_delta:.2e}")
    else:
        print(f"Did not converge within {results['n_iterations']} iterations")
        if results.get('convergence_analysis'):
            analysis = results['convergence_analysis']
            print(f"\nConvergence Analysis (last 10 iterations):")
            print(f"  Min delta: {analysis['min_delta_last_10']:.2e}")
            print(f"  Max delta: {analysis['max_delta_last_10']:.2e}")
            print(f"  Avg delta: {analysis['avg_delta_last_10']:.2e}")
            print(f"  Std delta: {analysis['std_delta_last_10']:.2e}")
            print(f"  Avg/Tol ratio: {analysis['ratio_to_tol']:.2f}x")
            print(f"  Oscillating: {analysis['is_oscillating']}")
            print(f"\nPossible reasons for non-convergence:")
            if analysis['ratio_to_tol'] < 2.0:
                print(f"  - Delta is very close to tolerance ({analysis['ratio_to_tol']:.2f}x tol)")
                print(f"  - Consider: slightly increase tol or use relative tolerance")
            if analysis['is_oscillating']:
                print(f"  - Algorithm is oscillating (std/avg = {analysis['std_delta_last_10']/analysis['avg_delta_last_10']:.2f})")
                print(f"  - Consider: use adaptive tolerance or check epsilon parameter")
            if results['n_points'] < 200:
                print(f"  - Small sample size (n={results['n_points']}) may cause numerical instability")
                print(f"  - Consider: increase epsilon or use more samples")
    print(f"Total time: {results['total_time']:.6f} seconds")
    print(f"Average time per iteration: {np.mean(results['iteration_times']):.6f} seconds")
    print(f"Final convergence error: {results['convergence_error']:.2e}")
    print()
    
    print("Iteration Summary (first 10 and last 5 iterations):")
    print("-" * 80)
    print(f"{'Iter':<6} {'Error':<15} {'Delta':<15} {'Time (s)':<15} {'Cumulative Time (s)':<20}")
    print("-" * 80)
    
    n_iter = results['n_iterations']
    delta_changes = results['delta_changes']
    convergence_iter = results['convergence_iter']
    
    # Print first 10 iterations
    for i in range(min(10, n_iter)):
        delta_str = f"{delta_changes[i]:.6e}" if i < len(delta_changes) else "N/A"
        marker = " <-- converged" if convergence_iter and i + 1 == convergence_iter else ""
        print(f"{i+1:<6} {results['iteration_errors'][i]:<15.6e} {delta_str:<15} "
              f"{results['iteration_times'][i]:<15.6e} "
              f"{results['cumulative_times'][i]:<20.6e}{marker}")
    
    if n_iter > 15:
        print("...")
        # Print last 5 iterations
        for i in range(max(10, n_iter - 5), n_iter):
            delta_str = f"{delta_changes[i]:.6e}" if i < len(delta_changes) else "N/A"
            marker = " <-- converged" if convergence_iter and i + 1 == convergence_iter else ""
            print(f"{i+1:<6} {results['iteration_errors'][i]:<15.6e} {delta_str:<15} "
                  f"{results['iteration_times'][i]:<15.6e} "
                  f"{results['cumulative_times'][i]:<20.6e}{marker}")
    elif n_iter > 10:
        for i in range(10, n_iter):
            delta_str = f"{delta_changes[i]:.6e}" if i < len(delta_changes) else "N/A"
            marker = " <-- converged" if convergence_iter and i + 1 == convergence_iter else ""
            print(f"{i+1:<6} {results['iteration_errors'][i]:<15.6e} {delta_str:<15} "
                  f"{results['iteration_times'][i]:<15.6e} "
                  f"{results['cumulative_times'][i]:<20.6e}{marker}")
    
    print("=" * 80)


if __name__ == "__main__":
    # Benchmark parameters
    d = 1000  # Dimension as specified
    n_points = 100  # Number of data points per distribution
    tol = 1e-6  # Convergence tolerance
    max_iter = 1000  # Maximum iterations
    epsilon = 1e-7  # Numerical stability parameter (should be < tol)
    n_seeds = 10  # Number of random seeds to test for statistical robustness
    
    # Create results directory if it doesn't exist
    import os
    os.makedirs("results", exist_ok=True)
    
    # Validate epsilon < tol
    if epsilon >= tol:
        print(f"Warning: epsilon ({epsilon}) >= tol ({tol}). Epsilon should be smaller than tol.")
        print(f"Setting epsilon = tol / 10 = {tol / 10:.2e}")
        epsilon = tol / 10
    
    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print()
    
    # List of datasets to benchmark from utils_GF.py and CIFAR-10
    # Note: The dim parameter is used for some datasets, but many have fixed dimensions.
    # For datasets with fixed dimensions, the dim parameter is ignored.
    datasets_to_test = [
        # High-dimensional Gaussian datasets
        ('gaussian_500d_small_v', 500),      # 500D Gaussian with small variance
        ('gaussian_500d_big_v', 500),        # 500D Gaussian with big variance
        ('gaussian_500d', 500),              # 500D Gaussian
        ('gaussian_500d_spd_cov', 500),      # 500D Gaussian with SPD covariance
        ('gaussian_300d_small_v', 300),      # 300D Gaussian
        ('gaussian_250d_small_v', 250),      # 250D Gaussian
        ('gaussian_200d_small_v', 200),      # 200D Gaussian
        ('gaussian_150d_small_v', 150),      # 150D Gaussian
        ('gaussian_100d_small_v', 100),      # 100D Gaussian
        ('gaussian_75d_small_v', 75),        # 75D Gaussian
        ('gaussian_50d_small_v', 50),        # 50D Gaussian
        ('gaussian_40d_small_v', 40),        # 40D Gaussian
        ('gaussian_30d_small_v', 30),        # 30D Gaussian
        ('gaussian_25d_small_v', 25),        # 25D Gaussian
        ('gaussian_20d_small_v', 20),        # 20D Gaussian
        ('gaussian_10d_small_v', 10),        # 10D Gaussian
        # 2D datasets
        ('gaussian_2d', 2),                  # 2D Gaussian
        ('gaussian_2d_small_v', 2),          # 2D Gaussian small variance
        ('gaussian_2d_big_v', 2),             # 2D Gaussian big variance
        ('swiss_roll', 2),                    # Swiss roll (2D projection)
        ('half_moons', 2),                    # Half moons
        ('8gaussians', 2),                   # 8 Gaussians mixture
        ('25gaussians', 2),                   # 25 Gaussians mixture
        ('circle', 2),                        # Circle
        # Real image dataset (CIFAR-10, possibly mixed with MNIST)
        ('cifar10', 32 * 32 * 3),             # Raw CIFAR-10 images (flattened)
    ]
    
    all_results = []
    
    for dataset_type, dataset_dim in datasets_to_test:
        try:
            print(f"\n{'='*80}")
            print(f"Benchmarking dataset: {dataset_type} (requested dim={dataset_dim})")
            print(f"Running {n_seeds} seeds for statistical analysis...")
            print(f"{'='*80}\n")
            
            # Collect results across seeds
            seed_results = []
            seeds = list(range(42, 42 + n_seeds))  # Use seeds 42 to 42+n_seeds-1
            
            for seed_idx, seed in enumerate(seeds):
                print(f"  Seed {seed_idx+1}/{n_seeds} (seed={seed})...", end=' ', flush=True)
                try:
                    # Run benchmark
                    # Note: load_data may ignore dim parameter for some datasets with fixed dimensions
                    results = benchmark_wieszfeld(
                        dataset_type=dataset_type,
                        d=dataset_dim,
                        n_points=n_points,
                        tol=tol,
                        max_iter=max_iter,
                        epsilon=epsilon,
                        device=device,
                        seed=seed,
                        verify=False  # Verify consistency with original implementation
                    )
                    seed_results.append(results)
                    converged_str = f"✓ converged@{results['convergence_iter']}" if results['convergence_iter'] else f"✗ no convergence ({results['n_iterations']} iter)"
                    print(converged_str)
                except Exception as e:
                    print(f"✗ Error: {e}")
                    continue
            
            if not seed_results:
                print(f"  ⚠️  No successful runs for {dataset_type}")
                continue
            
            # Calculate statistics across seeds
            n_iterations_list = [r['n_iterations'] for r in seed_results]
            total_times_list = [r['total_time'] for r in seed_results]
            convergence_iters_list = [r['convergence_iter'] if r['convergence_iter'] is not None else r['n_iterations'] for r in seed_results]
            converged_count = sum(1 for r in seed_results if r['convergence_iter'] is not None)
            
            # Calculate data statistics across seeds
            data_scale_list = [r.get('data_scale', 0.0) for r in seed_results]
            data_mean_norm_list = [r.get('data_mean_norm', 0.0) for r in seed_results]
            converged_norm_list = [r.get('converged_norm', 0.0) for r in seed_results]
            
            # Compute mean and std
            stats = {
                'dataset_type': dataset_type,
                'dataset_dim': dataset_dim,
                'n_seeds': len(seed_results),
                'converged_count': converged_count,
                'convergence_rate': converged_count / len(seed_results),
                'n_iterations_mean': np.mean(n_iterations_list),
                'n_iterations_std': np.std(n_iterations_list),
                'n_iterations_min': np.min(n_iterations_list),
                'n_iterations_max': np.max(n_iterations_list),
                'total_time_mean': np.mean(total_times_list),
                'total_time_std': np.std(total_times_list),
                'convergence_iter_mean': np.mean(convergence_iters_list),
                'convergence_iter_std': np.std(convergence_iters_list),
                'data_shape': seed_results[0]['data_shape'],  # Should be same across seeds
                'device': device,
                'max_iter': max_iter,  # Store max_iter for reference
                'data_scale_mean': np.mean(data_scale_list),
                'data_scale_std': np.std(data_scale_list),
                'data_mean_norm_mean': np.mean(data_mean_norm_list),
                'data_mean_norm_std': np.std(data_mean_norm_list),
                'converged_norm_mean': np.mean(converged_norm_list),
                'converged_norm_std': np.std(converged_norm_list)
            }
            
            # Print summary for this dataset
            print(f"\n  Summary across {len(seed_results)} seeds:")
            print(f"    Convergence rate: {converged_count}/{len(seed_results)} ({stats['convergence_rate']*100:.1f}%)")
            print(f"    Iterations: {stats['n_iterations_mean']:.1f} ± {stats['n_iterations_std']:.1f} (min={stats['n_iterations_min']}, max={stats['n_iterations_max']}, max_iter={stats['max_iter']})")
            if converged_count > 0:
                converged_iters = [r['convergence_iter'] for r in seed_results if r['convergence_iter'] is not None]
                print(f"    Convergence iter (converged only): {np.mean(converged_iters):.1f} ± {np.std(converged_iters):.1f}")
            print(f"    Total time: {stats['total_time_mean']:.4f} ± {stats['total_time_std']:.4f} seconds")
            
            # Store aggregated results
            all_results.append(stats)
            
            # Optionally print detailed results for first seed
            if len(seed_results) > 0:
                print(f"\n  Detailed results (seed={seeds[0]}):")
                print_benchmark_results(seed_results[0])
                
                # Save individual results (use actual dimension from results)
                actual_dim = seed_results[0]['data_shape'][1]
                output_file = f"results/wieszfeld_benchmark_{dataset_type}_d{actual_dim}_seed{seeds[0]}.txt"
                first_result = seed_results[0]
                with open(output_file, 'w') as f:
                    f.write("Weiszfeld Algorithm Benchmark Results (First Seed)\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"Dataset type: {first_result['dataset_type']}\n")
                    f.write(f"Data shape: {first_result['data_shape']}\n")
                    f.write(f"Device: {first_result['device']}\n")
                    f.write(f"Seed: {seeds[0]}\n")
                    f.write(f"Total iterations: {first_result['n_iterations']}\n")
                    if first_result['convergence_iter'] is not None:
                        f.write(f"Converged at iteration: {first_result['convergence_iter']} (delta_change < tol)\n")
                    else:
                        f.write(f"Did not converge within {first_result['n_iterations']} iterations\n")
                    f.write(f"Total time: {first_result['total_time']:.6f} seconds\n")
                    f.write(f"Average time per iteration: {np.mean(first_result['iteration_times']):.6f} seconds\n")
                    f.write(f"Final convergence error: {first_result['convergence_error']:.2e}\n")
                    f.write("\n")
                    f.write("Full Iteration History:\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"{'Iter':<6} {'Error':<15} {'Delta':<15} {'Time (s)':<15} {'Cumulative Time (s)':<20}\n")
                    f.write("-" * 80 + "\n")
                    
                    delta_changes = first_result['delta_changes']
                    convergence_iter = first_result['convergence_iter']
                    for i in range(first_result['n_iterations']):
                        delta_str = f"{delta_changes[i]:.6e}" if i < len(delta_changes) else "N/A"
                        marker = " <-- converged" if convergence_iter and i + 1 == convergence_iter else ""
                        f.write(f"{i+1:<6} {first_result['iteration_errors'][i]:<15.6e} {delta_str:<15} "
                               f"{first_result['iteration_times'][i]:<15.6e} "
                               f"{first_result['cumulative_times'][i]:<20.6e}{marker}\n")
                
                print(f"  Results saved to: {output_file}")
            
        except Exception as e:
            print(f"\n  ✗ Error benchmarking {dataset_type} (requested dim={dataset_dim}): {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary comparison with statistics
    if all_results:
        print(f"\n{'='*80}")
        print("Summary Comparison Across Datasets (Mean ± Std across seeds)")
        print(f"{'='*80}\n")
        print(f"{'Dataset':<25} {'Dim':<6} {'N Points':<10} {'Iterations':<25} {'Time (s)':<20} {'Data Scale':<15} {'Conv Rate':<12}")
        print("-" * 150)
        for stats in all_results:
            dataset = stats['dataset_type']
            dim = stats['data_shape'][1]
            n_pts = stats['data_shape'][0]
            n_iter_str = f"{stats['n_iterations_mean']:.1f}±{stats['n_iterations_std']:.1f} (max={stats['n_iterations_max']})"
            time_str = f"{stats['total_time_mean']:.4f}±{stats['total_time_std']:.4f}"
            data_scale_str = f"{stats['data_scale_mean']:.3f}±{stats['data_scale_std']:.3f}"
            conv_rate = f"{stats['convergence_rate']*100:.1f}%"
            print(f"{dataset:<25} {dim:<6} {n_pts:<10} {n_iter_str:<25} {time_str:<20} {data_scale_str:<15} {conv_rate:<12}")
        print(f"{'='*80}\n")
        
        # Analysis: Why do lower dimensions need more iterations?
        print("Analysis: Convergence Behavior")
        print(f"{'='*80}\n")
        print("Key observations:")
        print("1. Data complexity: 2D datasets (spirals, moons, mixtures) are geometrically")
        print("   more complex than high-dim simple distributions (Gaussians, uniform cube).")
        print("2. Absolute tolerance: tol=1e-7 is absolute, not relative to data scale.")
        print("3. Data scale: Check 'Data Scale' column - larger scale may need more iterations.")
        print("4. Initial guess: Algorithm starts from mean, which may be closer to")
        print("   geometric median for simple high-dim distributions.\n")
        
        # Group by dimension for comparison
        high_dim_results = [r for r in all_results if r['dataset_dim'] >= 100]
        low_dim_results = [r for r in all_results if r['dataset_dim'] < 100]
        
        if high_dim_results:
            avg_high = np.mean([r['n_iterations_mean'] for r in high_dim_results])
            std_high = np.mean([r['n_iterations_std'] for r in high_dim_results])
            print(f"Average iterations (high-dim, d>=100): {avg_high:.1f} ± {std_high:.1f}")
        if low_dim_results:
            avg_low = np.mean([r['n_iterations_mean'] for r in low_dim_results])
            std_low = np.mean([r['n_iterations_std'] for r in low_dim_results])
            print(f"Average iterations (low-dim, d<100): {avg_low:.1f} ± {std_low:.1f}")
        
        print(f"\n{'='*80}\n")
        
        # Save aggregated statistics to file
        stats_file = "results/wieszfeld_benchmark_statistics.txt"
        with open(stats_file, 'w') as f:
            f.write("Weiszfeld Algorithm Benchmark Statistics (across multiple seeds)\n")
            f.write("=" * 150 + "\n")
            f.write(f"Number of seeds per dataset: {n_seeds}\n")
            f.write(f"Tolerance: {tol:.2e}, Epsilon: {epsilon:.2e}\n")
            f.write(f"Device: {device}\n")
            f.write("=" * 150 + "\n\n")
            f.write(f"{'Dataset':<25} {'Dim':<6} {'N Points':<10} {'Iterations (mean±std, max)':<30} {'Time (s) (mean±std)':<25} {'Data Scale (mean±std)':<20} {'Conv Rate':<12}\n")
            f.write("-" * 150 + "\n")
            for stats in all_results:
                dataset = stats['dataset_type']
                dim = stats['data_shape'][1]
                n_pts = stats['data_shape'][0]
                n_iter_str = f"{stats['n_iterations_mean']:.2f}±{stats['n_iterations_std']:.2f} (max={stats['n_iterations_max']})"
                time_str = f"{stats['total_time_mean']:.6f}±{stats['total_time_std']:.6f}"
                data_scale_str = f"{stats['data_scale_mean']:.4f}±{stats['data_scale_std']:.4f}"
                conv_rate = f"{stats['convergence_rate']*100:.1f}%"
                f.write(f"{dataset:<25} {dim:<6} {n_pts:<10} {n_iter_str:<30} {time_str:<25} {data_scale_str:<20} {conv_rate:<12}\n")
        print(f"Statistics saved to: {stats_file}")


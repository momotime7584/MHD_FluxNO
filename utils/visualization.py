"""
Visualization utilities
"""

import numpy as np
import matplotlib.pyplot as plt
import torch


def plot_solution_comparison(U_true, U_pred, times, save_path='comparison.png'):
    """
    Plot comparison between true and predicted solutions
    
    Parameters:
    -----------
    U_true : ndarray or torch.Tensor (n_snapshots, nx, 7)
    U_pred : ndarray or torch.Tensor (n_snapshots, nx, 7)
    times : ndarray (n_snapshots,)
    save_path : str
    """
    if isinstance(U_true, torch.Tensor):
        U_true = U_true.cpu().numpy()
    if isinstance(U_pred, torch.Tensor):
        U_pred = U_pred.cpu().numpy()
    
    var_names = ['ρ', 'ρu_x', 'ρu_y', 'ρu_z', 'B_y', 'B_z', 'E']
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    
    # Select time indices to plot
    n_snapshots = len(times)
    time_indices = [0, n_snapshots//4, n_snapshots//2, 3*n_snapshots//4, n_snapshots-1]
    
    for i, (ax, name) in enumerate(zip(axes[:7], var_names)):
        for t_idx in time_indices:
            # True solution
            ax.plot(U_true[t_idx, :, i], alpha=0.7, linestyle='-',
                   label=f't={times[t_idx]:.2f} (true)')
            
            # Predicted solution
            ax.plot(U_pred[t_idx, :, i], alpha=0.7, linestyle='--',
                   label=f't={times[t_idx]:.2f} (pred)')
        
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_xlabel('x')
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=6, loc='best')
    
    axes[7].remove()
    axes[8].remove()
    
    plt.suptitle('Solution Comparison: True vs Predicted', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved comparison plot: {save_path}")


def plot_error_evolution(U_true, U_pred, times, save_path='error_evolution.png'):
    """
    Plot error evolution over time
    
    Parameters:
    -----------
    U_true : ndarray (n_snapshots, nx, 7)
    U_pred : ndarray (n_snapshots, nx, 7)
    times : ndarray (n_snapshots,)
    save_path : str
    """
    if isinstance(U_true, torch.Tensor):
        U_true = U_true.cpu().numpy()
    if isinstance(U_pred, torch.Tensor):
        U_pred = U_pred.cpu().numpy()
    
    # Compute errors
    error = np.abs(U_true - U_pred)
    
    # Relative L2 error over time
    l2_error = np.sqrt(np.mean(error**2, axis=1))  # (n_snapshots, 7)
    l2_norm_true = np.sqrt(np.mean(U_true**2, axis=1))
    rel_l2_error = l2_error / (l2_norm_true + 1e-10)
    
    # L∞ error over time
    linf_error = np.max(error, axis=1)  # (n_snapshots, 7)
    
    var_names = ['ρ', 'ρu_x', 'ρu_y', 'ρu_z', 'B_y', 'B_z', 'E']
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Relative L2 error
    for i, name in enumerate(var_names):
        axes[0].plot(times, rel_l2_error[:, i], label=name, linewidth=1.5)
    axes[0].set_xlabel('Time', fontsize=11)
    axes[0].set_ylabel('Relative L2 Error', fontsize=11)
    axes[0].set_title('Relative L2 Error Evolution', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # L∞ error
    for i, name in enumerate(var_names):
        axes[1].plot(times, linf_error[:, i], label=name, linewidth=1.5)
    axes[1].set_xlabel('Time', fontsize=11)
    axes[1].set_ylabel('L∞ Error', fontsize=11)
    axes[1].set_title('L∞ Error Evolution', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved error plot: {save_path}")


def plot_spacetime_evolution(U, times, var_index=0, var_name='ρ', save_path='spacetime.png'):
    """
    Plot spacetime evolution of a variable
    
    Parameters:
    -----------
    U : ndarray (n_snapshots, nx, 7)
    times : ndarray (n_snapshots,)
    var_index : int
        Variable index (0-6)
    var_name : str
        Variable name for title
    save_path : str
    """
    if isinstance(U, torch.Tensor):
        U = U.cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Transpose for imshow: (nx, n_snapshots)
    data = U[:, :, var_index].T
    
    im = ax.imshow(data, aspect='auto', origin='lower', cmap='viridis',
                  extent=[times[0], times[-1], 0, 1])
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('x', fontsize=12)
    ax.set_title(f'{var_name} Spacetime Evolution', fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(var_name, fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved spacetime plot: {save_path}")


def compute_error_metrics(U_true, U_pred):
    """
    Compute various error metrics
    
    Parameters:
    -----------
    U_true : ndarray or torch.Tensor (n_snapshots, nx, 7)
    U_pred : ndarray or torch.Tensor (n_snapshots, nx, 7)
    
    Returns:
    --------
    metrics : dict
        Dictionary with error metrics
    """
    if isinstance(U_true, torch.Tensor):
        U_true = U_true.cpu().numpy()
    if isinstance(U_pred, torch.Tensor):
        U_pred = U_pred.cpu().numpy()
    
    error = U_true - U_pred
    
    # L2 norm
    l2_error = np.sqrt(np.mean(error**2))
    l2_norm = np.sqrt(np.mean(U_true**2))
    rel_l2_error = l2_error / (l2_norm + 1e-10)
    
    # L∞ norm
    linf_error = np.max(np.abs(error))
    linf_norm = np.max(np.abs(U_true))
    rel_linf_error = linf_error / (linf_norm + 1e-10)
    
    # Per-variable metrics
    var_names = ['ρ', 'ρu_x', 'ρu_y', 'ρu_z', 'B_y', 'B_z', 'E']
    var_metrics = {}
    
    for i, name in enumerate(var_names):
        var_error = error[..., i]
        var_true = U_true[..., i]
        
        var_l2 = np.sqrt(np.mean(var_error**2))
        var_l2_norm = np.sqrt(np.mean(var_true**2))
        var_rel_l2 = var_l2 / (var_l2_norm + 1e-10)
        
        var_linf = np.max(np.abs(var_error))
        var_linf_norm = np.max(np.abs(var_true))
        var_rel_linf = var_linf / (var_linf_norm + 1e-10)
        
        var_metrics[name] = {
            'l2': var_l2,
            'rel_l2': var_rel_l2,
            'linf': var_linf,
            'rel_linf': var_rel_linf
        }
    
    metrics = {
        'l2': l2_error,
        'rel_l2': rel_l2_error,
        'linf': linf_error,
        'rel_linf': rel_linf_error,
        'variables': var_metrics
    }
    
    return metrics


def print_error_metrics(metrics):
    """Print error metrics in a nice format"""
    print("\n" + "="*70)
    print("Error Metrics")
    print("="*70)
    
    print(f"\nOverall:")
    print(f"  L2 Error: {metrics['l2']:.6e}")
    print(f"  Relative L2: {metrics['rel_l2']:.6e}")
    print(f"  L∞ Error: {metrics['linf']:.6e}")
    print(f"  Relative L∞: {metrics['rel_linf']:.6e}")
    
    print(f"\nPer Variable:")
    header = f"{'Variable':<10} {'L2':<12} {'Rel L2':<12} {'L∞':<12} {'Rel L∞':<12}"
    print(header)
    print("-" * len(header))
    
    for var_name, var_metric in metrics['variables'].items():
        print(f"{var_name:<10} "
              f"{var_metric['l2']:<12.4e} "
              f"{var_metric['rel_l2']:<12.4e} "
              f"{var_metric['linf']:<12.4e} "
              f"{var_metric['rel_linf']:<12.4e}")
    
    print("="*70 + "\n")


# Test
if __name__ == '__main__':
    print("\n" + "="*60)
    print("Testing visualization utilities")
    print("="*60 + "\n")
    
    # Generate dummy data
    n_snapshots = 100
    nx = 256
    
    U_true = np.random.randn(n_snapshots, nx, 7)
    U_pred = U_true + 0.1 * np.random.randn(n_snapshots, nx, 7)
    times = np.linspace(0.1, 0.6, n_snapshots)
    
    # Test plots
    plot_solution_comparison(U_true, U_pred, times, 'test_comparison.png')
    plot_error_evolution(U_true, U_pred, times, 'test_error.png')
    plot_spacetime_evolution(U_true, times, var_index=0, save_path='test_spacetime.png')
    
    # Test metrics
    metrics = compute_error_metrics(U_true, U_pred)
    print_error_metrics(metrics)
    
    print("="*60)
    print("✓ All tests passed!")
    print("="*60)

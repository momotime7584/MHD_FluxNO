"""
Dataset Generation Script

논문 Section 4.1:
- 500 training samples
- Each: 500 snapshots from t=0.1 to t=0.6
- Grid: 256 points
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data_generation.weno_solver import WENO_MHD_1D


def generate_dataset(n_samples=500, nx=256, T_start=0.1, T_end=0.6, 
                    n_snapshots=500, save_dir='data', test_mode=False):
    """
    Generate training dataset
    
    Parameters:
    -----------
    n_samples : int
        Number of training samples (논문: 500)
    nx : int
        Grid points (논문: 256)
    T_start, T_end : float
        Time range for snapshots (논문: 0.1 to 0.6)
    n_snapshots : int
        Snapshots per sample (논문: 500)
    save_dir : str
        Directory to save data
    test_mode : bool
        If True, generate only 1 sample for testing
    """
    
    if test_mode:
        n_samples = 1
        save_dir = os.path.join(save_dir, 'test')
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("1D MHD Dataset Generation")
    print("="*70)
    print(f"Configuration:")
    print(f"  Samples: {n_samples}")
    print(f"  Grid points: {nx}")
    print(f"  Time range: [{T_start}, {T_end}]")
    print(f"  Snapshots: {n_snapshots}")
    print(f"  Save to: {save_dir}")
    print("="*70 + "\n")
    
    # Initialize solver
    solver = WENO_MHD_1D(nx=nx, gamma=2.0, cfl=0.3)
    
    # Generate samples
    all_data = []
    
    for i in range(n_samples):
        print(f"\n{'─'*70}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'─'*70}")
        
        # Solve with different seed
        snapshots = solver.solve(
            T_start=T_start,
            T_end=T_end,
            n_snapshots=n_snapshots,
            seed=i,
            verbose=True
        )
        
        all_data.append(snapshots)
        
        # Intermediate save every 50 samples
        if (i + 1) % 50 == 0 or test_mode:
            temp_data = np.array(all_data)
            temp_path = os.path.join(save_dir, f'train_1d_partial_{i+1}.npy')
            np.save(temp_path, temp_data)
            
            size_mb = temp_data.nbytes / (1024**2)
            print(f"\n✓ Saved partial dataset: {temp_data.shape}")
            print(f"  Size: {size_mb:.1f} MB")
            print(f"  Path: {temp_path}")
    
    # Final save
    dataset = np.array(all_data)
    final_path = os.path.join(save_dir, 'train_1d_mhd.npy')
    np.save(final_path, dataset)
    
    size_gb = dataset.nbytes / (1024**3)
    
    print("\n" + "="*70)
    print("✓ Dataset Generation Complete!")
    print("="*70)
    print(f"  Shape: {dataset.shape}")
    print(f"  Expected: ({n_samples}, {n_snapshots}, {nx}, 7)")
    print(f"  Size: {size_gb:.2f} GB")
    print(f"  Saved to: {final_path}")
    print("="*70 + "\n")
    
    # Verify and visualize
    if test_mode:
        verify_and_visualize(dataset, save_dir)
    
    return dataset


def verify_and_visualize(data, save_dir):
    """Verify dataset and create visualizations"""
    
    print("\n" + "="*70)
    print("Dataset Verification")
    print("="*70)
    
    # Shape check
    print(f"\n1. Shape: {data.shape}")
    assert len(data.shape) == 4, "Wrong number of dimensions!"
    assert data.shape[-1] == 7, "Wrong number of variables!"
    print("   ✓ Shape is correct")
    
    # Physical constraints
    print(f"\n2. Physical Constraints:")
    sample = data[0]
    
    # Density > 0
    rho = sample[:, :, 0]
    print(f"   Density: [{rho.min():.3f}, {rho.max():.3f}]")
    assert np.all(rho > 0), "Negative density found!"
    print("   ✓ Density > 0")
    
    # Energy > 0
    E = sample[:, :, 6]
    print(f"   Energy: [{E.min():.3f}, {E.max():.3f}]")
    assert np.all(E > 0), "Negative energy found!"
    print("   ✓ Energy > 0")
    
    # Conservation check
    print(f"\n3. Conservation:")
    mass = np.sum(rho, axis=1)
    mass_std = np.std(mass) / np.mean(mass)
    print(f"   Mass variation: {mass_std:.2e}")
    if mass_std < 0.01:
        print("   ✓ Mass approximately conserved")
    else:
        print("   ⚠ Mass conservation may be violated (expected for MHD)")
    
    # Visualize
    print(f"\n4. Creating Visualizations...")
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    
    var_names = ['ρ', 'ρu_x', 'ρu_y', 'ρu_z', 'B_y', 'B_z', 'E']
    colors = plt.cm.viridis(np.linspace(0, 1, 6))
    
    for i, (ax, name) in enumerate(zip(axes[:7], var_names)):
        # Plot at different times
        time_indices = [0, 100, 200, 300, 400, 499]
        times = np.linspace(0.1, 0.6, 500)
        
        for j, t_idx in enumerate(time_indices):
            ax.plot(sample[t_idx, :, i], alpha=0.7, 
                   color=colors[j], label=f't={times[t_idx]:.2f}', linewidth=1)
        
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_xlabel('x', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='best')
    
    # Remove extra subplots
    for i in range(7, 9):
        axes[i].remove()
    
    plt.suptitle('1D MHD Solution Evolution', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    viz_path = os.path.join(save_dir, 'data_verification.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved to: {viz_path}")
    
    # Time evolution plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Density evolution
    im0 = axes[0].imshow(sample[:, :, 0].T, aspect='auto', 
                         extent=[0.1, 0.6, 0, 1], origin='lower', cmap='viridis')
    axes[0].set_xlabel('Time', fontsize=11)
    axes[0].set_ylabel('x', fontsize=11)
    axes[0].set_title('Density (ρ) Evolution', fontsize=12, fontweight='bold')
    plt.colorbar(im0, ax=axes[0], label='ρ')
    
    # Energy evolution
    im1 = axes[1].imshow(sample[:, :, 6].T, aspect='auto',
                         extent=[0.1, 0.6, 0, 1], origin='lower', cmap='plasma')
    axes[1].set_xlabel('Time', fontsize=11)
    axes[1].set_ylabel('x', fontsize=11)
    axes[1].set_title('Energy (E) Evolution', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=axes[1], label='E')
    
    plt.tight_layout()
    
    evo_path = os.path.join(save_dir, 'time_evolution.png')
    plt.savefig(evo_path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved to: {evo_path}")
    
    print("\n" + "="*70)
    print("✓ Verification Complete!")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Generate 1D MHD training dataset')
    parser.add_argument('--n_samples', type=int, default=500,
                       help='Number of samples (default: 500)')
    parser.add_argument('--nx', type=int, default=256,
                       help='Grid points (default: 256)')
    parser.add_argument('--t_start', type=float, default=0.1,
                       help='Start time (default: 0.1)')
    parser.add_argument('--t_end', type=float, default=0.6,
                       help='End time (default: 0.6)')
    parser.add_argument('--n_snapshots', type=int, default=500,
                       help='Snapshots per sample (default: 500)')
    parser.add_argument('--save_dir', type=str, default='data',
                       help='Save directory (default: data)')
    parser.add_argument('--test', action='store_true',
                       help='Test mode: generate only 1 sample')
    
    args = parser.parse_args()
    
    generate_dataset(
        n_samples=args.n_samples,
        nx=args.nx,
        T_start=args.t_start,
        T_end=args.t_end,
        n_snapshots=args.n_snapshots,
        save_dir=args.save_dir,
        test_mode=args.test
    )


if __name__ == '__main__':
    main()

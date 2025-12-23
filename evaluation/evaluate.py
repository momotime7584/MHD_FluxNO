"""
Evaluation Script

평가 기능:
1. Test 샘플에 대한 예측
2. 오차 계산 및 분석
3. 시각화
4. Long-term inference 테스트
"""

import sys
import os
import argparse
from pathlib import Path
import torch
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.flux_no_1d import FluxNO1D
from data_generation.weno_solver import WENO_MHD_1D
from utils.visualization import (
    plot_solution_comparison,
    plot_error_evolution,
    plot_spacetime_evolution,
    compute_error_metrics,
    print_error_metrics
)


def load_model(checkpoint_path, device='cuda'):
    """
    Load trained model from checkpoint
    
    Parameters:
    -----------
    checkpoint_path : str
        Path to checkpoint file
    device : str
        Device to load model on
        
    Returns:
    --------
    model : FluxNO1D
        Loaded model
    config : dict
        Model configuration
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    config = checkpoint.get('config', {
        'modes': 5,
        'width': 64,
        'depth': 3,
        'nx': 256
    })
    
    model = FluxNO1D(
        modes=config['modes'],
        width=config['width'],
        depth=config['depth'],
        nx=config['nx']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Config: {config}")
    print(f"  Parameters: {model.count_params():,}")
    
    return model, config


def evaluate_short_term(model, test_data, dt=0.001, device='cuda'):
    """
    Short-term evaluation on test samples
    
    Parameters:
    -----------
    model : FluxNO1D
    test_data : ndarray (n_test, n_snapshots, nx, 7)
    dt : float
    device : str
    
    Returns:
    --------
    results : dict
        Predictions and metrics
    """
    print("\n" + "="*70)
    print("Short-term Evaluation")
    print("="*70)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    n_test, n_snapshots, nx, n_vars = test_data.shape
    print(f"  Test samples: {n_test}")
    print(f"  Snapshots: {n_snapshots}")
    
    all_predictions = []
    all_metrics = []
    
    with torch.no_grad():
        for i in range(n_test):
            print(f"\n  Sample {i+1}/{n_test}...")
            
            # Initial condition
            U = torch.from_numpy(test_data[i, 0]).unsqueeze(0).float().to(device)
            
            predictions = [U.cpu().numpy()[0]]
            
            # Time march
            for t in range(n_snapshots - 1):
                U = model.time_step(U, dt)
                predictions.append(U.cpu().numpy()[0])
            
            predictions = np.array(predictions)
            all_predictions.append(predictions)
            
            # Compute metrics
            metrics = compute_error_metrics(test_data[i], predictions)
            all_metrics.append(metrics)
            
            print(f"    Rel L2: {metrics['rel_l2']:.4e}")
            print(f"    Rel L∞: {metrics['rel_linf']:.4e}")
    
    # Average metrics
    avg_metrics = {
        'l2': np.mean([m['l2'] for m in all_metrics]),
        'rel_l2': np.mean([m['rel_l2'] for m in all_metrics]),
        'linf': np.mean([m['linf'] for m in all_metrics]),
        'rel_linf': np.mean([m['rel_linf'] for m in all_metrics])
    }
    
    print(f"\n  Average Metrics:")
    print(f"    Rel L2: {avg_metrics['rel_l2']:.4e}")
    print(f"    Rel L∞: {avg_metrics['rel_linf']:.4e}")
    
    results = {
        'predictions': np.array(all_predictions),
        'ground_truth': test_data,
        'metrics': all_metrics,
        'avg_metrics': avg_metrics
    }
    
    return results


def evaluate_long_term(model, initial_condition, dt=0.001, n_steps=1000, device='cuda'):
    """
    Long-term inference test
    
    Parameters:
    -----------
    model : FluxNO1D
    initial_condition : ndarray (nx, 7)
    dt : float
    n_steps : int
    device : str
    
    Returns:
    --------
    trajectory : ndarray (n_steps+1, nx, 7)
    """
    print("\n" + "="*70)
    print(f"Long-term Inference ({n_steps} steps)")
    print("="*70)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    U = torch.from_numpy(initial_condition).unsqueeze(0).float().to(device)
    
    trajectory = [U.cpu().numpy()[0]]
    
    with torch.no_grad():
        for step in range(n_steps):
            U = model.time_step(U, dt)
            trajectory.append(U.cpu().numpy()[0])
            
            if (step + 1) % 100 == 0:
                print(f"  Step {step+1}/{n_steps}")
    
    trajectory = np.array(trajectory)
    
    print(f"  Final trajectory shape: {trajectory.shape}")
    print("="*70)
    
    return trajectory


def main():
    parser = argparse.ArgumentParser(description='Evaluate 1D MHD Flux NO')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--test_data', type=str, default=None,
                       help='Path to test data (if None, generate new)')
    parser.add_argument('--n_test', type=int, default=10,
                       help='Number of test samples to generate')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--long_term', action='store_true',
                       help='Perform long-term inference test')
    parser.add_argument('--long_term_steps', type=int, default=1000,
                       help='Number of steps for long-term test')
    
    args = parser.parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    print("1D MHD Flux NO Evaluation")
    print("="*70)
    
    # Load model
    model, config = load_model(args.checkpoint, device)
    
    # Generate or load test data
    if args.test_data is None:
        print(f"\nGenerating {args.n_test} test samples...")
        solver = WENO_MHD_1D(nx=256, gamma=2.0, cfl=0.3)
        
        test_data = []
        for i in range(args.n_test):
            print(f"  Sample {i+1}/{args.n_test}")
            snapshots = solver.solve(
                T_start=0.1,
                T_end=0.6,
                n_snapshots=500,
                seed=1000 + i,  # Different seeds from training
                verbose=False
            )
            test_data.append(snapshots)
        
        test_data = np.array(test_data)
        
        # Save test data
        test_data_path = os.path.join(args.output_dir, 'test_data.npy')
        np.save(test_data_path, test_data)
        print(f"  Saved test data: {test_data_path}")
    else:
        print(f"\nLoading test data from: {args.test_data}")
        test_data = np.load(args.test_data)
    
    # Short-term evaluation
    results = evaluate_short_term(model, test_data, dt=0.001, device=device)
    
    # Detailed metrics for first sample
    print("\n" + "="*70)
    print("Detailed Metrics (Sample 0)")
    print_error_metrics(results['metrics'][0])
    
    # Visualizations
    print("Creating visualizations...")
    times = np.linspace(0.1, 0.6, 500)
    
    # Comparison plot
    plot_solution_comparison(
        results['ground_truth'][0],
        results['predictions'][0],
        times,
        save_path=os.path.join(args.output_dir, 'comparison.png')
    )
    
    # Error evolution
    plot_error_evolution(
        results['ground_truth'][0],
        results['predictions'][0],
        times,
        save_path=os.path.join(args.output_dir, 'error_evolution.png')
    )
    
    # Spacetime plots
    for var_idx, var_name in enumerate(['ρ', 'ρu_x', 'ρu_y', 'ρu_z', 'B_y', 'B_z', 'E']):
        # True
        plot_spacetime_evolution(
            results['ground_truth'][0],
            times,
            var_index=var_idx,
            var_name=f'{var_name} (True)',
            save_path=os.path.join(args.output_dir, f'spacetime_{var_name}_true.png')
        )
        
        # Predicted
        plot_spacetime_evolution(
            results['predictions'][0],
            times,
            var_index=var_idx,
            var_name=f'{var_name} (Pred)',
            save_path=os.path.join(args.output_dir, f'spacetime_{var_name}_pred.png')
        )
    
    # Long-term inference
    if args.long_term:
        print("\nPerforming long-term inference...")
        
        initial_condition = test_data[0, 0]  # Use first snapshot of first sample
        trajectory = evaluate_long_term(
            model,
            initial_condition,
            dt=0.001,
            n_steps=args.long_term_steps,
            device=device
        )
        
        # Save trajectory
        traj_path = os.path.join(args.output_dir, 'long_term_trajectory.npy')
        np.save(traj_path, trajectory)
        print(f"Saved trajectory: {traj_path}")
        
        # Plot
        long_times = np.linspace(0.1, 0.1 + args.long_term_steps * 0.001, args.long_term_steps + 1)
        plot_spacetime_evolution(
            trajectory,
            long_times,
            var_index=0,
            var_name='ρ (Long-term)',
            save_path=os.path.join(args.output_dir, 'long_term_density.png')
        )
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print(f"Results saved to: {args.output_dir}")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()

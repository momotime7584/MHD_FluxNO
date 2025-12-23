"""
Training Script for Flux NO

논문 Section 4.2 설정:
- Optimizer: Adam (lr=1e-3, weight_decay=1e-3)
- Scheduler: CosineAnnealingWarmRestarts (T_0=100, eta_min=1e-4)
- Batch size: 5
- Epochs: 1000
- Loss weights: λ_tm=1.0, λ_consi=1.0, λ_tvd=5e-3, λ_∞=1.0
"""

import sys
import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.flux_no_1d import FluxNO1D
from training.dataset import MHD1DDataset
from training.loss import FluxNOLoss


def train(
    data_path='data/train_1d_mhd.npy',
    checkpoint_dir='checkpoints',
    batch_size=5,
    n_epochs=1000,
    lr=1e-3,
    weight_decay=1e-3,
    device='cuda',
    resume=None
):
    """
    Main training function
    
    Parameters:
    -----------
    data_path : str
        Path to training data
    checkpoint_dir : str
        Directory to save checkpoints
    batch_size : int
        Batch size (논문: 5)
    n_epochs : int
        Number of epochs (논문: 1000)
    lr : float
        Learning rate (논문: 1e-3)
    weight_decay : float
        Weight decay (논문: 1e-3)
    device : str
        Device ('cuda' or 'cpu')
    resume : str, optional
        Path to checkpoint to resume from
    """
    
    # Setup
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    print("1D MHD Flux NO Training")
    print("="*70)
    print(f"Configuration:")
    print(f"  Device: {device}")
    print(f"  Data: {data_path}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {n_epochs}")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    print("="*70 + "\n")
    
    # Dataset
    print("Loading dataset...")
    train_dataset = MHD1DDataset(data_path, dt=0.001, device='cpu')  # Keep on CPU, move batches to GPU
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # 0 for Windows compatibility
        pin_memory=(device.type == 'cuda')
    )
    
    dataset_info = train_dataset.get_sample_info()
    print(f"\nDataset info:")
    for key, value in dataset_info.items():
        print(f"  {key}: {value}")
    
    # Model
    print(f"\nInitializing model...")
    model = FluxNO1D(modes=5, width=64, depth=3, nx=256).to(device)
    
    model_info = model.get_model_info()
    print(f"Model info:")
    for key, value in model_info.items():
        print(f"  {key}: {value:,}")
    
    # Optimizer (논문 Section 4.2)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=100,
        eta_min=1e-4
    )
    
    # Loss
    criterion = FluxNOLoss(
        lambda_tm=1.0,
        lambda_consi=1.0,
        lambda_tvd=5e-3,
        lambda_inf=1.0,
        gamma=2.0
    )
    
    # Resume from checkpoint
    start_epoch = 0
    history = {'total': [], 'tm': [], 'consi': [], 'tvd': [], 'inf': []}
    
    if resume:
        print(f"\nResuming from checkpoint: {resume}")
        checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        history = checkpoint.get('history', history)
        print(f"  Resuming from epoch {start_epoch}")
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting training...")
    print(f"{'='*70}\n")
    
    for epoch in range(start_epoch, n_epochs):
        model.train()
        
        epoch_losses = {'total': 0.0, 'tm': 0.0, 'consi': 0.0, 'tvd': 0.0, 'inf': 0.0}
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}")
        
        for batch_idx, (batch_data, dt) in enumerate(pbar):
            # batch_data: (batch, n_snapshots, nx, 7)
            batch_data = batch_data.to(device)
            
            optimizer.zero_grad()
            
            total_loss = 0
            loss_dict_accum = {'tm': 0, 'consi': 0, 'tvd': 0, 'inf': 0}
            
            # Time marching over snapshots
            n_snapshots = batch_data.shape[1]
            
            for t in range(n_snapshots - 1):
                U_current = batch_data[:, t]
                U_next = batch_data[:, t + 1]
                
                # Compute loss
                loss, loss_dict = criterion(model, U_current, U_next, dt)
                total_loss += loss
                
                # Accumulate loss components
                for key in loss_dict_accum.keys():
                    loss_dict_accum[key] += loss_dict[key]
            
            # Backward
            total_loss.backward()
            
            # Gradient clipping (prevent explosion)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Optimizer step
            optimizer.step()
            
            # Update progress bar
            avg_loss = total_loss.item() / (n_snapshots - 1)
            epoch_losses['total'] += avg_loss
            for key in loss_dict_accum.keys():
                epoch_losses[key] += loss_dict_accum[key] / (n_snapshots - 1)
            
            pbar.set_postfix({
                'loss': f"{avg_loss:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
        
        # Average over batches
        n_batches = len(train_loader)
        for key in epoch_losses.keys():
            epoch_losses[key] /= n_batches
            history[key].append(epoch_losses[key])
        
        # Scheduler step
        scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{n_epochs} Summary:")
        print(f"  Total: {epoch_losses['total']:.6f}")
        print(f"  L_tm: {epoch_losses['tm']:.6f}")
        print(f"  L_consi: {epoch_losses['consi']:.6f}")
        print(f"  L_TVD: {epoch_losses['tvd']:.6f}")
        print(f"  L_∞: {epoch_losses['inf']:.6f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save checkpoint
        if (epoch + 1) % 100 == 0 or (epoch + 1) == n_epochs:
            checkpoint_path = os.path.join(checkpoint_dir, f'flux_no_1d_epoch{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'history': history,
                'config': {
                    'modes': 5,
                    'width': 64,
                    'depth': 3,
                    'nx': 256,
                    'batch_size': batch_size,
                    'lr': lr,
                    'weight_decay': weight_decay
                }
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
        # Plot history
        if (epoch + 1) % 10 == 0:
            plot_history(history, save_path=os.path.join(checkpoint_dir, 'training_history.png'))
    
    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"{'='*70}\n")
    
    return model, history


def plot_history(history, save_path='training_history.png'):
    """
    Plot training history
    
    Parameters:
    -----------
    history : dict
        Dictionary with loss history
    save_path : str
        Path to save figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    keys = ['total', 'tm', 'consi', 'tvd', 'inf']
    titles = ['Total Loss', 'Time Marching', 'Consistency', 'TVD', 'L∞']
    
    for i, (key, title) in enumerate(zip(keys, titles)):
        if len(history[key]) > 0:
            axes[i].plot(history[key], linewidth=1.5)
            axes[i].set_title(title, fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Epoch', fontsize=10)
            axes[i].set_ylabel('Loss', fontsize=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_yscale('log')
    
    # Remove extra subplot
    axes[5].remove()
    
    plt.suptitle('Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train 1D MHD Flux NO')
    
    parser.add_argument('--data_path', type=str, default='data/train_1d_mhd.npy',
                       help='Path to training data')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--batch_size', type=int, default=5,
                       help='Batch size (default: 5)')
    parser.add_argument('--epochs', type=int, default=1000,
                       help='Number of epochs (default: 1000)')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-3,
                       help='Weight decay (default: 1e-3)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    train(
        data_path=args.data_path,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        resume=args.resume
    )


if __name__ == '__main__':
    main()

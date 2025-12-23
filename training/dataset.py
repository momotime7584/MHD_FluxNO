"""
PyTorch Dataset for 1D MHD
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class MHD1DDataset(Dataset):
    """
    Dataset for 1D MHD training
    
    Data shape: (n_samples, n_snapshots, nx, 7)
    """
    
    def __init__(self, data_path, dt=0.001, device='cpu'):
        """
        Parameters:
        -----------
        data_path : str
            Path to .npy file
        dt : float
            Time step between snapshots
        device : str
            Device to load data ('cpu' or 'cuda')
        """
        # Load data
        data = np.load(data_path)
        self.data = torch.from_numpy(data).float().to(device)
        self.dt = dt
        
        print(f"Dataset loaded from: {data_path}")
        print(f"  Shape: {self.data.shape}")
        print(f"  Device: {device}")
        print(f"  Time step: {dt}")
        
        # Check shape
        assert len(self.data.shape) == 4, "Expected 4D data"
        assert self.data.shape[-1] == 7, "Expected 7 variables"
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Returns:
        --------
        snapshots : torch.Tensor (n_snapshots, nx, 7)
        dt : float
        """
        return self.data[idx], self.dt
    
    def get_sample_info(self):
        """Get dataset information"""
        n_samples, n_snapshots, nx, n_vars = self.data.shape
        
        info = {
            'n_samples': n_samples,
            'n_snapshots': n_snapshots,
            'nx': nx,
            'n_vars': n_vars,
            'dt': self.dt,
            'total_size_gb': self.data.element_size() * self.data.nelement() / (1024**3)
        }
        
        return info


# Test
if __name__ == '__main__':
    import os
    
    print("\n" + "="*60)
    print("Testing MHD1DDataset")
    print("="*60 + "\n")
    
    # You need to generate data first!
    data_path = '../data/test/train_1d_mhd.npy'
    
    if not os.path.exists(data_path):
        print(f"⚠ Data file not found: {data_path}")
        print("Please run: python data_generation/generate_dataset.py --test")
    else:
        dataset = MHD1DDataset(data_path)
        
        print("\nDataset info:")
        info = dataset.get_sample_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        print(f"\nTest __getitem__:")
        snapshots, dt = dataset[0]
        print(f"  Snapshots shape: {snapshots.shape}")
        print(f"  dt: {dt}")
        
        print("\n✓ Test passed!")
    
    print("="*60)

"""
1D Fourier Neural Operator (FNO)

논문의 FNO 구조:
- Modes: 5
- Width: 64  
- Depth: 3
- Activation: GELU
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """
    Spectral convolution in Fourier space
    FNO의 핵심 연산
    """
    
    def __init__(self, in_channels, out_channels, modes):
        """
        Parameters:
        -----------
        in_channels : int
            Input channels
        out_channels : int
            Output channels
        modes : int
            Number of Fourier modes to keep
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        # Complex-valued weights for Fourier multiplication
        # Xavier/He initialization
        scale = (1.0 / (in_channels * out_channels))**0.5
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, 2)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        -----------
        x : torch.Tensor
            Input (batch, in_channels, nx)
            
        Returns:
        --------
        out : torch.Tensor
            Output (batch, out_channels, nx)
        """
        batch_size = x.shape[0]
        
        # FFT: (batch, in_channels, nx) -> (batch, in_channels, nx//2+1)
        x_ft = torch.fft.rfft(x)
        
        # Initialize output in Fourier space
        out_ft = torch.zeros(
            batch_size, 
            self.out_channels, 
            x.size(-1) // 2 + 1,
            dtype=torch.cfloat,
            device=x.device
        )
        
        # Multiply with weights (only up to modes)
        # Einstein summation: batch, input, modes -> batch, output, modes
        out_ft[:, :, :self.modes] = torch.einsum(
            "bix,iox->box",
            x_ft[:, :, :self.modes],
            torch.view_as_complex(self.weights)
        )
        
        # IFFT: (batch, out_channels, nx//2+1) -> (batch, out_channels, nx)
        x_out = torch.fft.irfft(out_ft, n=x.size(-1))
        
        return x_out


class FourierLayer1D(nn.Module):
    """
    Single Fourier layer
    = Spectral convolution + Local convolution + Activation
    """
    
    def __init__(self, width, modes):
        """
        Parameters:
        -----------
        width : int
            Channel width
        modes : int
            Number of Fourier modes
        """
        super().__init__()
        
        # Global: Spectral convolution
        self.spectral_conv = SpectralConv1d(width, width, modes)
        
        # Local: 1x1 convolution (CNN with kernel_size=1)
        self.w = nn.Conv1d(width, width, 1)
        
        # Activation
        self.activation = nn.GELU()
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        -----------
        x : torch.Tensor (batch, width, nx)
        
        Returns:
        --------
        out : torch.Tensor (batch, width, nx)
        """
        # Global + Local
        x1 = self.spectral_conv(x)
        x2 = self.w(x)
        x = x1 + x2
        
        # Nonlinearity
        x = self.activation(x)
        
        return x


class FNO1D(nn.Module):
    """
    1D Fourier Neural Operator
    
    Architecture:
        Lifting → Fourier Layers → Projection
    """
    
    def __init__(self, modes=5, width=64, depth=3, in_dim=56, out_dim=1):
        """
        Parameters:
        -----------
        modes : int
            Number of Fourier modes (논문: 5)
        width : int
            Hidden dimension (논문: 64)
        depth : int
            Number of Fourier layers (논문: 3)
        in_dim : int
            Input dimension (7 vars * 8 stencil = 56 for 1D MHD)
        out_dim : int
            Output dimension (1 for ρ or E, 3 for u, 2 for B)
        """
        super().__init__()
        
        self.modes = modes
        self.width = width
        self.depth = depth
        
        # Lifting: map input to hidden dimension
        self.fc0 = nn.Linear(in_dim, width)
        
        # Fourier layers
        self.fourier_layers = nn.ModuleList([
            FourierLayer1D(width, modes) for _ in range(depth)
        ])
        
        # Projection: map hidden dimension to output
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_dim)
        
        self.activation = nn.GELU()
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        -----------
        x : torch.Tensor (batch, nx, in_dim)
            Input at grid points
            
        Returns:
        --------
        out : torch.Tensor (batch, nx, out_dim)
            Output at grid points
        """
        # x: (batch, nx, in_dim)
        
        # Lifting
        x = self.fc0(x)  # (batch, nx, width)
        x = x.permute(0, 2, 1)  # (batch, width, nx) for conv
        
        # Fourier layers
        for layer in self.fourier_layers:
            x = layer(x)
        
        # Back to (batch, nx, width)
        x = x.permute(0, 2, 1)
        
        # Projection
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        
        return x  # (batch, nx, out_dim)
    
    def count_params(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Test and utility functions
def test_spectral_conv():
    """Test spectral convolution"""
    print("Testing SpectralConv1d...")
    
    batch_size = 4
    in_channels = 32
    out_channels = 64
    nx = 256
    modes = 5
    
    layer = SpectralConv1d(in_channels, out_channels, modes)
    x = torch.randn(batch_size, in_channels, nx)
    
    y = layer(x)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    print(f"  Expected: ({batch_size}, {out_channels}, {nx})")
    
    assert y.shape == (batch_size, out_channels, nx), "Wrong output shape!"
    print("✓ Test passed!\n")


def test_fourier_layer():
    """Test Fourier layer"""
    print("Testing FourierLayer1D...")
    
    batch_size = 4
    width = 64
    nx = 256
    modes = 5
    
    layer = FourierLayer1D(width, modes)
    x = torch.randn(batch_size, width, nx)
    
    y = layer(x)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    
    assert y.shape == x.shape, "Shape changed!"
    print("✓ Test passed!\n")


def test_fno1d():
    """Test full FNO"""
    print("Testing FNO1D...")
    
    batch_size = 4
    nx = 256
    in_dim = 56  # 7 vars * 8 stencil
    out_dim = 1
    
    model = FNO1D(modes=5, width=64, depth=3, in_dim=in_dim, out_dim=out_dim)
    x = torch.randn(batch_size, nx, in_dim)
    
    y = model(x)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    print(f"  Expected: ({batch_size}, {nx}, {out_dim})")
    print(f"  Parameters: {model.count_params():,}")
    
    assert y.shape == (batch_size, nx, out_dim), "Wrong output shape!"
    print("✓ Test passed!\n")


def test_different_outputs():
    """Test FNO with different output dimensions"""
    print("Testing FNO1D with different output dims...")
    
    configs = [
        ('ρ', 1),
        ('u', 3),
        ('B', 2),
        ('E', 1)
    ]
    
    for name, out_dim in configs:
        model = FNO1D(modes=5, width=64, depth=3, in_dim=56, out_dim=out_dim)
        x = torch.randn(2, 256, 56)
        y = model(x)
        
        print(f"  {name}: input {x.shape} -> output {y.shape}")
        print(f"    Parameters: {model.count_params():,}")
        
        assert y.shape == (2, 256, out_dim), f"Wrong shape for {name}!"
    
    print("✓ All tests passed!\n")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("FNO1D - Unit Tests")
    print("="*60 + "\n")
    
    test_spectral_conv()
    test_fourier_layer()
    test_fno1d()
    test_different_outputs()
    
    print("="*60)
    print("All tests passed!")
    print("="*60)

"""
Flux Neural Operator for 1D MHD

논문 Section 3.1:
- Separate FNO models for each physical variable
- ρ: 1 output
- u: 3 outputs (ux, uy, uz)
- B: 2 outputs (By, Bz, Bx는 constant)
- E: 1 output
"""

import torch
import torch.nn as nn
from models.fno_1d import FNO1D


class FluxNO1D(nn.Module):
    """
    Flux Neural Operator for 1D Ideal MHD
    
    논문 Equation (9):
    U^{j+1} = U^j + (Δt/Δx)(G_left - G_right)
    
    여기서 G는 neural operator가 근사한 numerical flux
    """
    
    def __init__(self, modes=5, width=64, depth=3, nx=256):
        """
        Parameters:
        -----------
        modes : int
            Fourier modes (논문: 5)
        width : int
            Hidden dimension (논문: 64)
        depth : int
            Number of layers (논문: 3)
        nx : int
            Grid points (논문: 256)
        """
        super().__init__()
        
        self.modes = modes
        self.width = width
        self.depth = depth
        self.nx = nx
        self.dx = 1.0 / nx
        
        # Stencil: 8 points (shifts from -3 to 4, or -4 to 3)
        # Input dimension: 7 variables × 8 stencil points = 56
        in_dim = 7 * 8
        
        # Separate FNO for each physical variable (논문 Section 3.1)
        self.flux_rho = FNO1D(modes, width, depth, in_dim=in_dim, out_dim=1)
        self.flux_u = FNO1D(modes, width, depth, in_dim=in_dim, out_dim=3)
        self.flux_B = FNO1D(modes, width, depth, in_dim=in_dim, out_dim=2)
        self.flux_E = FNO1D(modes, width, depth, in_dim=in_dim, out_dim=1)
    
    def create_stencil(self, U, shift_min=-3, shift_max=4):
        """
        Create concatenated stencil for WENO-like approximation
        
        Parameters:
        -----------
        U : torch.Tensor (batch, nx, 7)
            Conservative variables
        shift_min, shift_max : int
            Range of circular shifts
            
        Returns:
        --------
        U_stencil : torch.Tensor (batch, nx, 56)
            Concatenated shifted values
        """
        stencils = []
        
        for shift in range(shift_min, shift_max + 1):
            # Circular shift (periodic boundary)
            stencils.append(torch.roll(U, shifts=shift, dims=1))
        
        # Concatenate along last dimension
        U_stencil = torch.cat(stencils, dim=-1)
        
        return U_stencil
    
    def forward(self, U_stencil):
        """
        Compute numerical flux from stencil
        
        Parameters:
        -----------
        U_stencil : torch.Tensor (batch, nx, 56)
            Concatenated stencil
            
        Returns:
        --------
        flux : torch.Tensor (batch, nx, 7)
            Numerical flux [f_ρ, f_u, f_B, f_E]
        """
        # Separate FNOs for each variable
        f_rho = self.flux_rho(U_stencil)  # (batch, nx, 1)
        f_u = self.flux_u(U_stencil)      # (batch, nx, 3)
        f_B = self.flux_B(U_stencil)      # (batch, nx, 2)
        f_E = self.flux_E(U_stencil)      # (batch, nx, 1)
        
        # Concatenate: [f_ρ, f_ux, f_uy, f_uz, f_By, f_Bz, f_E]
        flux = torch.cat([f_rho, f_u, f_B, f_E], dim=-1)
        
        return flux
    
    def compute_residual(self, U, dt):
        """
        Compute residual ΔR for time update
        
        논문 Equation (9):
        ΔR = (Δt/Δx)(G_left - G_right)
        
        Parameters:
        -----------
        U : torch.Tensor (batch, nx, 7)
            Current state
        dt : float
            Time step
            
        Returns:
        --------
        residual : torch.Tensor (batch, nx, 7)
            Residual for time update
        """
        # Left flux: stencil from -3 to 4
        U_left_stencil = self.create_stencil(U, shift_min=-3, shift_max=4)
        G_left = self.forward(U_left_stencil)
        
        # Right flux: stencil from -4 to 3
        U_right_stencil = self.create_stencil(U, shift_min=-4, shift_max=3)
        G_right = self.forward(U_right_stencil)
        
        # Residual
        residual = (dt / self.dx) * (G_left - G_right)
        
        return residual
    
    def time_step(self, U, dt):
        """
        Single time step
        
        U^{n+1} = U^n + ΔR
        
        Parameters:
        -----------
        U : torch.Tensor (batch, nx, 7)
        dt : float
        
        Returns:
        --------
        U_next : torch.Tensor (batch, nx, 7)
        """
        residual = self.compute_residual(U, dt)
        U_next = U + residual
        return U_next
    
    def multi_step(self, U, dt, n_steps):
        """
        Multiple time steps
        
        Parameters:
        -----------
        U : torch.Tensor (batch, nx, 7)
        dt : float
        n_steps : int
        
        Returns:
        --------
        trajectory : list of torch.Tensor
            [U^0, U^1, ..., U^n]
        """
        trajectory = [U.clone()]
        
        for _ in range(n_steps):
            U = self.time_step(U, dt)
            trajectory.append(U.clone())
        
        return trajectory
    
    def count_params(self):
        """Count total trainable parameters"""
        total = 0
        for name, param in self.named_parameters():
            if param.requires_grad:
                total += param.numel()
        return total
    
    def get_model_info(self):
        """Get detailed model information"""
        info = {
            'total_params': self.count_params(),
            'flux_rho_params': self.flux_rho.count_params(),
            'flux_u_params': self.flux_u.count_params(),
            'flux_B_params': self.flux_B.count_params(),
            'flux_E_params': self.flux_E.count_params(),
        }
        return info


# Test functions
def test_stencil_creation():
    """Test stencil creation"""
    print("Testing stencil creation...")
    
    batch_size = 2
    nx = 256
    
    model = FluxNO1D(nx=nx)
    U = torch.randn(batch_size, nx, 7)
    
    # Left stencil: -3 to 4 (8 points)
    U_left = model.create_stencil(U, -3, 4)
    print(f"  U shape: {U.shape}")
    print(f"  Left stencil shape: {U_left.shape}")
    print(f"  Expected: ({batch_size}, {nx}, 56)")
    
    assert U_left.shape == (batch_size, nx, 56), "Wrong stencil shape!"
    
    # Right stencil: -4 to 3 (8 points)
    U_right = model.create_stencil(U, -4, 3)
    print(f"  Right stencil shape: {U_right.shape}")
    
    assert U_right.shape == (batch_size, nx, 56), "Wrong stencil shape!"
    print("✓ Test passed!\n")


def test_flux_computation():
    """Test flux computation"""
    print("Testing flux computation...")
    
    batch_size = 2
    nx = 256
    
    model = FluxNO1D(nx=nx)
    U = torch.randn(batch_size, nx, 7)
    
    U_stencil = model.create_stencil(U, -3, 4)
    flux = model.forward(U_stencil)
    
    print(f"  Input stencil: {U_stencil.shape}")
    print(f"  Output flux: {flux.shape}")
    print(f"  Expected: ({batch_size}, {nx}, 7)")
    
    assert flux.shape == (batch_size, nx, 7), "Wrong flux shape!"
    print("✓ Test passed!\n")


def test_residual_computation():
    """Test residual computation"""
    print("Testing residual computation...")
    
    batch_size = 2
    nx = 256
    dt = 0.001
    
    model = FluxNO1D(nx=nx)
    U = torch.randn(batch_size, nx, 7)
    
    residual = model.compute_residual(U, dt)
    
    print(f"  Input U: {U.shape}")
    print(f"  Residual: {residual.shape}")
    print(f"  dt: {dt}")
    print(f"  Residual range: [{residual.min().item():.6f}, {residual.max().item():.6f}]")
    
    assert residual.shape == U.shape, "Wrong residual shape!"
    print("✓ Test passed!\n")


def test_time_step():
    """Test time step"""
    print("Testing time step...")
    
    batch_size = 2
    nx = 256
    dt = 0.001
    
    model = FluxNO1D(nx=nx)
    U = torch.randn(batch_size, nx, 7)
    
    U_next = model.time_step(U, dt)
    
    print(f"  U: {U.shape}")
    print(f"  U_next: {U_next.shape}")
    print(f"  Change: {torch.abs(U_next - U).max().item():.6f}")
    
    assert U_next.shape == U.shape, "Wrong shape after time step!"
    print("✓ Test passed!\n")


def test_multi_step():
    """Test multiple time steps"""
    print("Testing multiple time steps...")
    
    batch_size = 1
    nx = 256
    dt = 0.001
    n_steps = 5
    
    model = FluxNO1D(nx=nx)
    U = torch.randn(batch_size, nx, 7)
    
    trajectory = model.multi_step(U, dt, n_steps)
    
    print(f"  Initial U: {U.shape}")
    print(f"  Steps: {n_steps}")
    print(f"  Trajectory length: {len(trajectory)} (should be {n_steps+1})")
    
    for i, U_i in enumerate(trajectory):
        print(f"    Step {i}: shape {U_i.shape}")
    
    assert len(trajectory) == n_steps + 1, "Wrong trajectory length!"
    print("✓ Test passed!\n")


def test_model_info():
    """Test model information"""
    print("Testing model info...")
    
    model = FluxNO1D(modes=5, width=64, depth=3, nx=256)
    info = model.get_model_info()
    
    print(f"  Model Information:")
    for key, value in info.items():
        print(f"    {key}: {value:,}")
    
    # 논문 Table 6: ~8M parameters 예상
    print(f"\n  Total parameters: {info['total_params']:,}")
    print(f"  Expected: ~8M (논문 Table 6)")
    
    print("✓ Test passed!\n")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("FluxNO1D - Unit Tests")
    print("="*60 + "\n")
    
    test_stencil_creation()
    test_flux_computation()
    test_residual_computation()
    test_time_step()
    test_multi_step()
    test_model_info()
    
    print("="*60)
    print("All tests passed!")
    print("="*60)

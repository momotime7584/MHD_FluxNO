"""
Loss Functions for Flux NO

논문 Section 3.2:
- L_tm: Time marching loss (Eq. 11)
- L_consi: Consistency loss (Eq. 8)
- L_TVD: Total Variation Diminishing loss (Eq. 12)
- L_∞: L-infinity loss (Eq. 15)
"""

import torch
import torch.nn as nn


class FluxNOLoss(nn.Module):
    """
    Combined loss function for Flux NO
    
    Total Loss = λ_tm·L_tm + λ_consi·L_consi + λ_tvd·L_TVD + λ_∞·L_∞
    """
    
    def __init__(self, lambda_tm=1.0, lambda_consi=1.0, lambda_tvd=5e-3, lambda_inf=1.0, gamma=2.0):
        """
        Parameters:
        -----------
        lambda_tm : float
            Weight for time marching loss (논문: 1.0)
        lambda_consi : float
            Weight for consistency loss (논문: 1.0)
        lambda_tvd : float
            Weight for TVD loss (논문: 5e-3)
        lambda_inf : float
            Weight for L∞ loss (논문: 1.0)
        gamma : float
            Ratio of specific heats (논문: 2.0 for 1D)
        """
        super().__init__()
        
        self.lambda_tm = lambda_tm
        self.lambda_consi = lambda_consi
        self.lambda_tvd = lambda_tvd
        self.lambda_inf = lambda_inf
        self.gamma = gamma
    
    def forward(self, model, U_current, U_next, dt):
        """
        Compute total loss
        
        Parameters:
        -----------
        model : FluxNO1D
            Flux Neural Operator model
        U_current : torch.Tensor (batch, nx, 7)
            Current state
        U_next : torch.Tensor (batch, nx, 7)
            Next state (ground truth)
        dt : float
            Time step
            
        Returns:
        --------
        total_loss : torch.Tensor (scalar)
        loss_dict : dict
            Individual loss components
        """
        # Predict residual
        residual = model.compute_residual(U_current, dt)
        U_pred = U_current + residual
        
        # 1. Time marching loss (Eq. 11)
        loss_tm = self.time_marching_loss(U_pred, U_next)
        
        # 2. Consistency loss (Eq. 8)
        # Need to compute flux at U_current for consistency
        U_repeat = U_current.unsqueeze(2).repeat(1, 1, 8, 1)  # Repeat 8 times
        U_stencil = U_repeat.reshape(U_repeat.shape[0], U_repeat.shape[1], -1)
        flux_pred = model.forward(U_stencil)
        loss_consi = self.consistency_loss(flux_pred, U_current)
        
        # 3. TVD loss (Eq. 12)
        loss_tvd = self.tvd_loss(U_pred, U_current)
        
        # 4. L∞ loss (Eq. 15)
        loss_inf = self.linf_loss(U_pred, U_next)
        
        # Total loss
        total_loss = (
            self.lambda_tm * loss_tm +
            self.lambda_consi * loss_consi +
            self.lambda_tvd * loss_tvd +
            self.lambda_inf * loss_inf
        )
        
        # Return components for logging
        loss_dict = {
            'tm': loss_tm.item(),
            'consi': loss_consi.item(),
            'tvd': loss_tvd.item(),
            'inf': loss_inf.item(),
            'total': total_loss.item()
        }
        
        return total_loss, loss_dict
    
    def time_marching_loss(self, U_pred, U_target):
        """
        Time marching loss (Eq. 11)
        
        L_tm = ||U_pred - U_target||²
        """
        return torch.mean((U_pred - U_target)**2)
    
    def consistency_loss(self, flux_pred, U):
        """
        Consistency loss (Eq. 8)
        
        L_consi = ||G(u,u,...,u) - f(u)||²
        
        Ensures G(u,u,...,u) = f(u) for uniform inputs
        """
        flux_physical = self.compute_physical_flux(U)
        return torch.mean((flux_pred - flux_physical)**2)
    
    def tvd_loss(self, U_next, U_current):
        """
        TVD loss (Eq. 12)
        
        L_TVD = [TV(U_next) - TV(U_current)]²₊
        
        where [x]₊ = max(0, x) and TV is total variation
        """
        def total_variation(U):
            # U: (batch, nx, 7)
            # TV = Σ|U_{i+1} - U_i|
            diff = torch.abs(U[:, 1:, :] - U[:, :-1, :])
            tv = torch.sum(diff, dim=(1, 2))  # Sum over space and variables
            return tv
        
        tv_next = total_variation(U_next)
        tv_current = total_variation(U_current)
        
        # Soft constraint: penalize increase in TV
        violation = torch.clamp(tv_next - tv_current, min=0)
        loss = torch.mean(violation**2)
        
        return loss
    
    def linf_loss(self, U_pred, U_target):
        """
        L∞ loss (Eq. 15)
        
        L_∞ = Σ_l sup_{j,k} |U_pred - U_target|
        
        Sum over variables, max over spatial points
        """
        error = torch.abs(U_pred - U_target)
        
        # For each variable, take max over spatial points
        # error: (batch, nx, 7)
        max_errors = []
        for var in range(7):
            max_err = torch.max(error[:, :, var].reshape(error.shape[0], -1), dim=1)[0]
            max_errors.append(max_err)
        
        # Sum over variables, mean over batch
        loss = torch.mean(torch.stack(max_errors).sum(dim=0))
        
        return loss
    
    def compute_physical_flux(self, U):
        """
        Compute physical flux f(U) for 1D ideal MHD
        논문 Section 2.1
        
        Parameters:
        -----------
        U : torch.Tensor (batch, nx, 7)
            Conservative variables [ρ, ρu_x, ρu_y, ρu_z, B_y, B_z, E]
            
        Returns:
        --------
        F : torch.Tensor (batch, nx, 7)
            Physical flux
        """
        # Extract variables
        rho = U[..., 0]
        rho_ux = U[..., 1]
        rho_uy = U[..., 2]
        rho_uz = U[..., 3]
        By = U[..., 4]
        Bz = U[..., 5]
        E = U[..., 6]
        
        # Primitive variables
        ux = rho_ux / (rho + 1e-10)
        uy = rho_uy / (rho + 1e-10)
        uz = rho_uz / (rho + 1e-10)
        Bx = 1.0  # Constant in 1D
        
        # Pressure
        u_squared = ux**2 + uy**2 + uz**2
        B_squared = Bx**2 + By**2 + Bz**2
        p = (self.gamma - 1.0) * (E - 0.5*rho*u_squared - 0.5*B_squared)
        p_star = p + 0.5 * B_squared
        
        # Flux components
        F = torch.zeros_like(U)
        F[..., 0] = rho * ux
        F[..., 1] = rho * ux**2 + p_star - Bx**2
        F[..., 2] = rho * ux * uy - Bx * By
        F[..., 3] = rho * ux * uz - Bx * Bz
        F[..., 4] = By * ux - Bx * uy
        F[..., 5] = Bz * ux - Bx * uz
        F[..., 6] = (E + p_star) * ux - Bx * (ux*Bx + uy*By + uz*Bz)
        
        return F


# Test functions
def test_loss_computation():
    """Test loss computation"""
    print("Testing loss computation...")
    
    from models.flux_no_1d import FluxNO1D
    
    batch_size = 2
    nx = 256
    dt = 0.001
    
    model = FluxNO1D(nx=nx)
    criterion = FluxNOLoss()
    
    U_current = torch.randn(batch_size, nx, 7)
    U_next = torch.randn(batch_size, nx, 7)
    
    loss, loss_dict = criterion(model, U_current, U_next, dt)
    
    print(f"  Total loss: {loss.item():.6f}")
    print(f"  Components:")
    for key, value in loss_dict.items():
        print(f"    {key}: {value:.6f}")
    
    assert loss.item() > 0, "Loss should be positive!"
    print("✓ Test passed!\n")


def test_physical_flux():
    """Test physical flux computation"""
    print("Testing physical flux computation...")
    
    criterion = FluxNOLoss(gamma=2.0)
    
    batch_size = 2
    nx = 256
    
    # Create physically reasonable state
    U = torch.zeros(batch_size, nx, 7)
    U[..., 0] = 1.0  # rho = 1
    U[..., 1] = 0.1  # rho*ux = 0.1
    U[..., 4] = 0.1  # By = 0.1
    U[..., 6] = 1.5  # E = 1.5
    
    F = criterion.compute_physical_flux(U)
    
    print(f"  U shape: {U.shape}")
    print(f"  F shape: {F.shape}")
    print(f"  F range: [{F.min().item():.6f}, {F.max().item():.6f}]")
    
    assert F.shape == U.shape, "Flux should have same shape as U!"
    print("✓ Test passed!\n")


def test_individual_losses():
    """Test individual loss components"""
    print("Testing individual losses...")
    
    criterion = FluxNOLoss()
    
    U1 = torch.randn(2, 256, 7)
    U2 = torch.randn(2, 256, 7)
    
    # Time marching loss
    loss_tm = criterion.time_marching_loss(U1, U2)
    print(f"  L_tm: {loss_tm.item():.6f}")
    
    # Consistency loss
    loss_consi = criterion.consistency_loss(U1, U1)
    print(f"  L_consi: {loss_consi.item():.6f}")
    
    # TVD loss
    loss_tvd = criterion.tvd_loss(U1, U2)
    print(f"  L_TVD: {loss_tvd.item():.6f}")
    
    # L∞ loss
    loss_inf = criterion.linf_loss(U1, U2)
    print(f"  L_∞: {loss_inf.item():.6f}")
    
    print("✓ Test passed!\n")


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    
    print("\n" + "="*60)
    print("FluxNOLoss - Unit Tests")
    print("="*60 + "\n")
    
    test_physical_flux()
    test_individual_losses()
    test_loss_computation()
    
    print("="*60)
    print("All tests passed!")
    print("="*60)

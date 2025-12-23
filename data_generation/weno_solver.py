"""
1D Ideal MHD WENO-JS Solver

논문 Section 2.2 구현:
- WENO-JS (5th order)
- RK4 time integration
- Periodic boundary conditions
"""

import numpy as np
from numba import jit


class WENO_MHD_1D:
    """1D Ideal MHD solver with WENO-JS scheme"""
    
    def __init__(self, nx=256, gamma=2.0, cfl=0.3):
        """
        Parameters:
        -----------
        nx : int
            Number of grid points (논문: 256)
        gamma : float
            Ratio of specific heats (논문: 2.0 for 1D)
        cfl : float
            CFL number (논문: 0.3)
        """
        self.nx = nx
        self.gamma = gamma
        self.cfl = cfl
        self.dx = 1.0 / nx
        self.x = np.linspace(0, 1, nx, endpoint=False)
        
    def generate_initial_condition(self, seed=None):
        """
        Generate initial condition using Gaussian random field
        논문 Section 4.1
        
        Returns:
        --------
        U : ndarray (nx, 7)
            Conservative variables [ρ, ρu_x, ρu_y, ρu_z, B_y, B_z, E]
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Initial density (constant)
        rho = np.ones(self.nx)
        
        # Velocity components (Gaussian random field, scaled by 0.3)
        ux = self._gaussian_random_field_1d() * 0.3
        uy = self._gaussian_random_field_1d() * 0.3
        uz = self._gaussian_random_field_1d() * 0.3
        
        # Magnetic field
        Bx = np.ones(self.nx)  # Constant in 1D
        By = self._gaussian_random_field_1d() * 0.3
        Bz = self._gaussian_random_field_1d() * 0.3
        
        # Energy: E = 1.0 + (1/2)ρu² + (1/2)B²
        u_squared = ux**2 + uy**2 + uz**2
        B_squared = Bx**2 + By**2 + Bz**2
        E = 1.0 + 0.5 * rho * u_squared + 0.5 * B_squared
        
        # Pack into conservative variables
        U = np.zeros((self.nx, 7))
        U[:, 0] = rho
        U[:, 1] = rho * ux
        U[:, 2] = rho * uy
        U[:, 3] = rho * uz
        U[:, 4] = By
        U[:, 5] = Bz
        U[:, 6] = E
        
        return U
    
    def _gaussian_random_field_1d(self):
        """
        Generate 1D Gaussian random field
        Covariance: k(x,y) = exp(-100(x-y)²)
        """
        # Fourier space
        k_freq = np.fft.fftfreq(self.nx, d=1.0/self.nx)
        
        # Power spectrum from covariance
        # k(x,y) = exp(-100(x-y)²) → Fourier: P(k) ∝ exp(-k²/400)
        P_k = np.exp(-k_freq**2 / 400.0)
        P_k[0] = 0  # Zero mean
        
        # Random phases
        phases = np.random.randn(self.nx) + 1j * np.random.randn(self.nx)
        
        # Generate field in Fourier space
        field_k = np.sqrt(P_k) * phases
        field = np.fft.ifft(field_k).real
        
        # Normalize to unit std
        if np.std(field) > 1e-10:
            field = field / np.std(field)
        
        return field
    
    def solve(self, T_start=0.1, T_end=0.6, n_snapshots=500, seed=None, verbose=True):
        """
        Solve 1D MHD from T_start to T_end
        논문 Section 4.1: t ∈ [0.1, 0.6], 500 snapshots
        
        Parameters:
        -----------
        T_start : float
            Start time for saving snapshots (after warm-up)
        T_end : float
            End time
        n_snapshots : int
            Number of snapshots to save
        seed : int, optional
            Random seed for initial condition
        verbose : bool
            Print progress
            
        Returns:
        --------
        snapshots : ndarray (n_snapshots, nx, 7)
            Solution snapshots at equally spaced times
        """
        if verbose:
            print(f"{'='*60}")
            print(f"Solving 1D MHD (seed={seed})")
            print(f"  Grid: {self.nx} points")
            print(f"  Time: {T_start} → {T_end}")
            print(f"  Snapshots: {n_snapshots}")
            print(f"{'='*60}")
        
        # Initial condition
        U = self.generate_initial_condition(seed)
        
        # Warm-up phase: 0 → T_start
        if verbose:
            print(f"\nPhase 1: Warm-up (0 → {T_start})")
        
        t = 0.0
        step = 0
        while t < T_start:
            # Adaptive time step (CFL condition)
            max_speed = self._estimate_max_wave_speed(U)
            dt = self.cfl * self.dx / max_speed
            
            # Don't overshoot T_start
            if t + dt > T_start:
                dt = T_start - t
            
            # RK4 step
            U = self._rk4_step(U, dt)
            t += dt
            step += 1
            
            if verbose and step % 500 == 0:
                print(f"  Step {step:6d}, t={t:.4f}, dt={dt:.6f}")
        
        if verbose:
            print(f"  Completed: {step} steps")
        
        # Save snapshots: T_start → T_end
        if verbose:
            print(f"\nPhase 2: Saving snapshots ({T_start} → {T_end})")
        
        snapshots = []
        times = np.linspace(T_start, T_end, n_snapshots)
        
        for i, t_target in enumerate(times):
            # Time-march to t_target
            while t < t_target - 1e-10:  # Small tolerance
                max_speed = self._estimate_max_wave_speed(U)
                dt = self.cfl * self.dx / max_speed
                
                # Don't overshoot t_target
                if t + dt > t_target:
                    dt = t_target - t
                
                U = self._rk4_step(U, dt)
                t += dt
            
            # Save snapshot
            snapshots.append(U.copy())
            
            if verbose and (i + 1) % 100 == 0:
                print(f"  Snapshot {i+1:3d}/{n_snapshots}, t={t:.4f}")
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"✓ Solution complete!")
            print(f"{'='*60}\n")
        
        return np.array(snapshots)
    
    def _rk4_step(self, U, dt):
        """4th order Runge-Kutta time step"""
        k1 = self._compute_spatial_derivative(U)
        k2 = self._compute_spatial_derivative(U + 0.5 * dt * k1)
        k3 = self._compute_spatial_derivative(U + 0.5 * dt * k2)
        k4 = self._compute_spatial_derivative(U + dt * k3)
        
        return U + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    
    def _compute_spatial_derivative(self, U):
        """
        Compute -∂F/∂x using WENO reconstruction
        
        Returns:
        --------
        dUdt : ndarray (nx, 7)
            Time derivative ∂U/∂t = -∂F/∂x
        """
        # Compute physical flux
        F = compute_flux(U, self.gamma)
        
        # WENO reconstruction for each variable
        dUdt = np.zeros_like(U)
        
        for var in range(7):
            # WENO reconstruction at cell interfaces
            f_plus_half = weno5_reconstruction(F[:, var])
            
            # Finite difference: -∂F/∂x
            # f_{i+1/2} - f_{i-1/2}
            f_minus_half = np.roll(f_plus_half, 1)
            
            dUdt[:, var] = -(f_plus_half - f_minus_half) / self.dx
        
        return dUdt
    
    def _estimate_max_wave_speed(self, U):
        """
        Estimate maximum wave speed for CFL condition
        
        Max speed = |u| + c_f
        where c_f is fast magnetosonic speed
        """
        rho = U[:, 0]
        rho_u = U[:, 1:4]
        E = U[:, 6]
        
        # Velocity
        u = rho_u / (rho[:, np.newaxis] + 1e-10)
        u_mag = np.sqrt(np.sum(u**2, axis=1))
        
        # Magnetic field
        Bx = 1.0
        By = U[:, 4]
        Bz = U[:, 5]
        B_squared = Bx**2 + By**2 + Bz**2
        
        # Pressure
        u_squared = np.sum(u**2, axis=1)
        p = (self.gamma - 1) * (E - 0.5*rho*u_squared - 0.5*B_squared)
        
        # Sound speed
        cs = np.sqrt(self.gamma * p / (rho + 1e-10))
        
        # Alfven speed
        ca = np.sqrt(B_squared / (rho + 1e-10))
        
        # Fast magnetosonic speed (approximate)
        cf = np.sqrt(cs**2 + ca**2)
        
        max_speed = np.max(u_mag + cf)
        
        return max_speed


@jit(nopython=True)
def compute_flux(U, gamma):
    """
    Compute physical flux F(U) for 1D ideal MHD
    논문 Section 2.1
    
    Parameters:
    -----------
    U : ndarray (nx, 7)
        Conservative variables [ρ, ρu_x, ρu_y, ρu_z, B_y, B_z, E]
    gamma : float
        Ratio of specific heats
        
    Returns:
    --------
    F : ndarray (nx, 7)
        Flux in x-direction
    """
    nx = U.shape[0]
    F = np.zeros_like(U)
    
    for i in range(nx):
        # Extract variables
        rho = U[i, 0]
        rho_ux = U[i, 1]
        rho_uy = U[i, 2]
        rho_uz = U[i, 3]
        By = U[i, 4]
        Bz = U[i, 5]
        E = U[i, 6]
        
        # Primitive variables
        ux = rho_ux / rho
        uy = rho_uy / rho
        uz = rho_uz / rho
        Bx = 1.0  # Constant in 1D
        
        # Pressure
        u_squared = ux**2 + uy**2 + uz**2
        B_squared = Bx**2 + By**2 + Bz**2
        p = (gamma - 1.0) * (E - 0.5*rho*u_squared - 0.5*B_squared)
        p_star = p + 0.5 * B_squared  # Total pressure
        
        # Flux components
        F[i, 0] = rho * ux
        F[i, 1] = rho * ux**2 + p_star - Bx**2
        F[i, 2] = rho * ux * uy - Bx * By
        F[i, 3] = rho * ux * uz - Bx * Bz
        F[i, 4] = By * ux - Bx * uy
        F[i, 5] = Bz * ux - Bx * uz
        F[i, 6] = (E + p_star) * ux - Bx * (ux*Bx + uy*By + uz*Bz)
    
    return F


def weno5_reconstruction(f):
    """
    WENO-JS 5th order reconstruction
    논문 Section 2.2 - Jiang & Shu (1996)
    
    Parameters:
    -----------
    f : ndarray (nx,)
        Function values at cell centers
        
    Returns:
    --------
    f_reconstructed : ndarray (nx,)
        Reconstructed values at cell interfaces i+1/2
    """
    n = len(f)
    f_recon = np.zeros(n)
    
    eps = 1e-6  # Small number to avoid division by zero
    
    for i in range(n):
        # Periodic indices
        im2 = (i - 2) % n
        im1 = (i - 1) % n
        i0 = i
        ip1 = (i + 1) % n
        ip2 = (i + 2) % n
        
        # Three candidate stencils
        v = np.array([f[im2], f[im1], f[i0], f[ip1], f[ip2]])
        
        # Smoothness indicators β_k
        beta0 = (13.0/12.0) * (v[0] - 2*v[1] + v[2])**2 + \
                (1.0/4.0) * (v[0] - 4*v[1] + 3*v[2])**2
        
        beta1 = (13.0/12.0) * (v[1] - 2*v[2] + v[3])**2 + \
                (1.0/4.0) * (v[1] - v[3])**2
        
        beta2 = (13.0/12.0) * (v[2] - 2*v[3] + v[4])**2 + \
                (1.0/4.0) * (3*v[2] - 4*v[3] + v[4])**2
        
        # Ideal weights (for 5th order accuracy)
        d0, d1, d2 = 0.1, 0.6, 0.3
        
        # Nonlinear weights (WENO-JS)
        alpha0 = d0 / (eps + beta0)**2
        alpha1 = d1 / (eps + beta1)**2
        alpha2 = d2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        
        # Polynomial reconstructions (3rd order polynomials)
        p0 = (1.0/3.0)*v[0] - (7.0/6.0)*v[1] + (11.0/6.0)*v[2]
        p1 = -(1.0/6.0)*v[1] + (5.0/6.0)*v[2] + (1.0/3.0)*v[3]
        p2 = (1.0/3.0)*v[2] + (5.0/6.0)*v[3] - (1.0/6.0)*v[4]
        
        # WENO reconstruction
        f_recon[i] = w0*p0 + w1*p1 + w2*p2
    
    return f_recon


# Test functions
def test_gaussian_field():
    """Test Gaussian random field generation"""
    print("Testing Gaussian random field...")
    solver = WENO_MHD_1D(nx=256)
    field = solver._gaussian_random_field_1d()
    
    print(f"  Mean: {np.mean(field):.6f} (should be ~0)")
    print(f"  Std: {np.std(field):.6f} (should be ~1)")
    print(f"  Min: {np.min(field):.6f}")
    print(f"  Max: {np.max(field):.6f}")
    print("✓ Test passed!\n")


def test_initial_condition():
    """Test initial condition generation"""
    print("Testing initial condition...")
    solver = WENO_MHD_1D(nx=256)
    U = solver.generate_initial_condition(seed=0)
    
    print(f"  Shape: {U.shape} (should be (256, 7))")
    print(f"  Density range: [{U[:, 0].min():.3f}, {U[:, 0].max():.3f}]")
    print(f"  Energy range: [{U[:, 6].min():.3f}, {U[:, 6].max():.3f}]")
    
    assert U.shape == (256, 7), "Wrong shape!"
    assert np.all(U[:, 0] > 0), "Negative density!"
    assert np.all(U[:, 6] > 0), "Negative energy!"
    print("✓ Test passed!\n")


def test_flux_computation():
    """Test flux computation"""
    print("Testing flux computation...")
    solver = WENO_MHD_1D(nx=256)
    U = solver.generate_initial_condition(seed=0)
    F = compute_flux(U, solver.gamma)
    
    print(f"  Flux shape: {F.shape} (should be (256, 7))")
    print(f"  Flux range: [{F.min():.3f}, {F.max():.3f}]")
    print("✓ Test passed!\n")


def test_time_step():
    """Test single time step"""
    print("Testing time step...")
    solver = WENO_MHD_1D(nx=256)
    U0 = solver.generate_initial_condition(seed=0)
    
    dt = 0.0001
    U1 = solver._rk4_step(U0, dt)
    
    print(f"  Change in density: {np.max(np.abs(U1[:, 0] - U0[:, 0])):.6f}")
    print(f"  Change in energy: {np.max(np.abs(U1[:, 6] - U0[:, 6])):.6f}")
    
    assert np.all(U1[:, 0] > 0), "Negative density after step!"
    print("✓ Test passed!\n")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("WENO MHD 1D Solver - Unit Tests")
    print("="*60 + "\n")
    
    test_gaussian_field()
    test_initial_condition()
    test_flux_computation()
    test_time_step()
    
    print("="*60)
    print("All tests passed!")
    print("="*60)

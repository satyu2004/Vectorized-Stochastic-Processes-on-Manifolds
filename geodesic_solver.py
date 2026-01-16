import numpy as np
import torch
torch.set_default_dtype(torch.float64)
from torchdiffeq import odeint

class Immersed_Manifold:
    def __init__(self, immersion, chart=None):
        self.immersion = immersion
        self.chart = chart

    def compute_partial_derivatives(self, pts):
        """
        Computes the partial derivatives of the immersion function.

        Args:
            pts (torch.Tensor): Tensor of shape (N, 2) representing the parameter space points (u, v).

        Returns:
            torch.Tensor: Tensor of shape (N, 2, 2) containing the partial derivatives.
        """
        pts.requires_grad_(True)
        immersed_pts = self.immersion(pts)
        # dimension = immersed_pts.shape[-1]
        jac = torch.stack([torch.autograd.grad(immersed_pts[:, i], pts, torch.ones_like(immersed_pts[:, i]), create_graph=True)[0] for i in range(3)], dim=1).transpose(1,2)
        return jac

    def compute_metric_tensor(self, pts):
        """
        Computes the metric tensor (first fundamental form).

        Args:
            pts (torch.Tensor): Tensor of shape (N, 2) representing the parameter space points.

        Returns:
            torch.Tensor: Tensor of shape (N, 2, 2) representing the metric tensor.
        """
        x_uv = self.compute_partial_derivatives(pts)
        G = torch.einsum('nid,njd->nij', x_uv, x_uv)
    
        return G


    def compute_inverse_metric_tensor(self, pts):
        """
        Computes the inverse of the metric tensor.

        Args:
            pts (torch.Tensor): Tensor of shape (N, 2) representing the parameter space points.

        Returns:
            torch.Tensor: Tensor of shape (N, 2, 2) representing the inverse metric tensor.
        """
        G = (self.compute_metric_tensor(pts)).detach()
        det_G = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
        inv_det_G = 1.0 / det_G
        g11 = G[:, 0, 0]
        g12 = G[:, 0, 1]
        g22 = G[:, 1, 1]
        return torch.stack([torch.stack([g22, -g12], dim=-1) * inv_det_G.unsqueeze(-1),
                            torch.stack([-g12, g11], dim=-1) * inv_det_G.unsqueeze(-1)], dim=-2)

    def compute_christoffel_symbols(self, pts):
        """
        Computes the Christoffel symbols of the second kind.

        Args:
            pts (torch.Tensor): Tensor of shape (N, 2) representing the parameter space points.

        Returns:
            torch.Tensor: Tensor of shape (N, 2, 2, 2) representing the Christoffel symbols.
        """
        pts.requires_grad_(True)
        G = self.compute_metric_tensor(pts)
        G_inv = self.compute_inverse_metric_tensor(pts)

        # New implementation using einsum
        # Compute partial derivatives of the metric tensor components
        dG = torch.zeros(pts.shape[0], 2, 2, 2, device=pts.device, dtype=pts.dtype)
        
        # Get indices for all metric tensor components
        indices = [(i, j) for i in range(2) for j in range(2)]
        
        # Compute all metric tensor derivatives in one go
        for idx, (i, j) in enumerate(indices):
            g_grad = torch.autograd.grad(G[:, i, j].sum(), pts, create_graph=True)[0]
            dG[:, :, i, j] = g_grad.detach()
        
        # Christoffel symbols formula: Gamma^k_ij = 0.5 * G^kl * (∂_i G_jl + ∂_j G_il - ∂_l G_ij)
        # Where ∂_i means partial derivative with respect to coordinate i
        
        # Using einsum to compute all components at once
        term1 = torch.einsum('nkl,nijl->nkij', G_inv, dG)
        term2 = torch.einsum('nkl,njil->nkij', G_inv, dG)
        term3 = torch.einsum('nkl,nlij->nkij', G_inv, dG)
        
        # Combine terms according to Christoffel formula
        Gamma = 0.5 * (term1 + term2 - term3)
  
        return Gamma
    


    def geodesic_rhs(self, t, Z):
        """
        Computes the right-hand side of the geodesic equation as a first-order system.

        Args:
            t (float): Time parameter (not used, but required for odeint).
            Z (torch.Tensor): Tensor of shape (N, 4) representing [u, v, du_dt, dv_dt].

        Returns:
            torch.Tensor: Tensor of shape (N, 4) representing [du_dt, dv_dt, d^2u_dt2, d^2v_dt2].
        """
        # New implementation using einsum
        # Extract positions and velocities
        positions = Z[:, :2]  # [u, v]
        velocities = Z[:, 2:]  # [du_dt, dv_dt]
        
        # Compute Christoffel symbols at current positions
        G = self.compute_christoffel_symbols(positions)
        
        # Calculate accelerations using a single einsum operation
        # Γᵏᵢⱼ v^i v^j = accelerations
        accelerations = -torch.einsum('nkij,ni,nj->nk', G, velocities, velocities)
        
        rhs = torch.cat([velocities, accelerations], dim=1)

        # Combine velocities and accelerations
        # Assert that rhs does not contain infinities or NaNs
        if torch.isnan(rhs).any():
            raise ValueError("rhs contains NaNs")
        if torch.isinf(rhs).any():
            raise ValueError("rhs contains infinities")
        if torch._is_zerotensor(rhs):
            raise ValueError("rhs is a zero tensor")

        return rhs


    def exp(self, base_pts, velocities, rtol=1e-10, atol=1e-12):
        """
        Solves the geodesic equation and returns the solution at t=1.

        Args:
            Z (torch.Tensor): Tensor of shape (N, 2) representing the base points (u, v).
            V (torch.Tensor): Tensor of shape (N, 2) representing the initial velocities (du_dt, dv_dt).
            t_span (torch.Tensor): Time points at which solution is to be evaluated
        Returns:
            torch.Tensor: Tensor of shape (N, 4) representing the solution [u(1), v(1), du_dt(1), dv_dt(1)].
        """
        print("Starting exponential map computation...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device: {device}")
        base_pts = base_pts.to(device)
        velocities = velocities.to(device)
        # print(f"base_pts.shape: {base_pts.shape}, velocities.shape: {velocities.shape}")
        initial_state = torch.cat([base_pts, velocities], dim=-1).to(device)
        # print(f"initial_state.shape: {initial_state.shape}")
        t_span = torch.tensor(np.arange(0, 1, 0.1), dtype=torch.float64).to(device)
        # t_span = torch.linspace(0, 1, 100, dtype=torch.float64)  # 100 time points from 0 to 1
        print("Calling ODE solver...")
        solution = odeint(self.geodesic_rhs, initial_state, t_span, rtol=rtol, atol=atol)


        # return solution[-1][:,:2]  # Return the solution at t=1
        return solution[-1]
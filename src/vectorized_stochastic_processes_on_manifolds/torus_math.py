import torch
torch.set_default_dtype(torch.float64)
from .geodesic_solver import Immersed_Manifold

class Torus:
    def __init__(self, a, c):
        self.a = a
        self.c = c
    def immersion(self, point):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x = point[..., 0]
        y = point[..., 1]
        X = (self.c + self.a * torch.cos(y)) * torch.cos(x)
        Y = (self.c + self.a * torch.cos(y)) * torch.sin(x)
        Z = self.a * torch.sin(y)
        return torch.stack([X, Y, Z], axis=-1).to(device)

    def jacobian_matrix_batch(self, pts):
        a,c = self.a, self.c
        x, y = pts[..., 0], pts[..., 1]
        first_row = torch.stack([-(c + a * torch.cos(y)) * torch.sin(x) , -a * torch.sin(y) * torch.cos(x)],dim=-1)
        second_row = torch.stack([(c + a * torch.cos(y)) * torch.cos(x) , -a * torch.sin(y) * torch.sin(x)],dim=-1)
        third_row = torch.stack([torch.zeros_like(x) , a * torch.cos(y) ],dim=-1)
        jacobians = torch.stack([first_row, second_row, third_row], dim=1)
        return jacobians

    def exp(self, base_pts, velocities):
        immersed_manifold = Immersed_Manifold(self.immersion)
        return immersed_manifold.exp(base_pts, velocities)

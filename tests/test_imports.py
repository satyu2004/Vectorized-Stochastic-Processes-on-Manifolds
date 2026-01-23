import sys
import pathlib
# Ensure src is on path for local imports
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch
from vectorized_stochastic_processes_on_manifolds import Torus

def test_torus_jacobian_batch():
    t = Torus(a=1.0, c=2.0)
    pts = torch.tensor([[0.1, 0.2], [1.0, 2.0]], dtype=torch.float64)
    J = t.jacobian_matrix_batch(pts)
    assert J.shape[0] == 2
    assert J.shape[1] == 3
    assert J.shape[2] == 2

"""Compatibility shim: re-export Immersed_Manifold from the package implementation.

This keeps existing top-level scripts working while the real implementation
lives in `src/vectorized_stochastic_processes_on_manifolds/geodesic_solver.py`.
"""
import sys
import pathlib

# Ensure the `src` directory is on sys.path so `vectorized_stochastic_processes_on_manifolds`
# can be imported without an editable install.
_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here / "src"))

from vectorized_stochastic_processes_on_manifolds.geodesic_solver import Immersed_Manifold

__all__ = ["Immersed_Manifold"]
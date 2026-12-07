"""Projections from orbit occupancy to a local number density."""
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .evolution import Distribution

def reconstruct_density(solution: Distribution, radii: ArrayLike, order: int = 32) -> NDArray:
    """Local n_b/n_infty with shape (time, radius), from the point velocity integral."""
    r = np.atleast_1d(np.asarray(radii, dtype=float))
    if r.ndim != 1 or np.any(~np.isfinite(r) | (r <= 0)) or order < 2:
        raise ValueError("positive finite radii and quadrature order >= 2 required")
    grid = solution.grid
    weights = np.zeros((len(r), grid.n))
    for i, radius in enumerate(r):
        if grid.m.inner <= radius <= grid.m.outer:
            weights[i] = grid.at_r(radius, order)[0]
    return solution.occupation @ weights.T

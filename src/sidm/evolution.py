"""Public interface to the validated orbit-averaged six-channel solver."""
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .phase3.phase_space import Grid, model
from .phase3.collision_operator import Kernel
from .phase3.evolution_solver import evolve

@dataclass(frozen=True)
class Distribution:
    grid: Grid
    times: NDArray
    occupation: NDArray
    steps: int
    minimum_stage: float

    @property
    def cell_numbers(self) -> NDArray:
        """Bound populations in units of n_infty*r_h³ for each time and cell."""
        return self.occupation * self.grid.H

def evolve_distribution(boundary: str, times: ArrayLike, *, ne: int = 12, nj: int = 5,
                        level: int = 15, seed: int = 3041, xmin: float = .004,
                        core: float = .35, inner: float = .5, losscone: bool = True) -> Distribution:
    """Evolve an initially empty population. Times are measured in tau_s."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("times must be a strictly increasing nonnegative vector")
    if ne < 2 or nj < 1 or not 1 <= level <= 30:
        raise ValueError("invalid energy/angle grid or Sobol level")
    if boundary == "B" and not 0 < xmin < 1:
        raise ValueError("B requires 0 < xmin < 1")
    if boundary == "A" and not 0 < inner < 1:
        raise ValueError("A requires 0 < inner < 1 on this split energy grid")
    if boundary == "D" and not 0 < core < 1:
        raise ValueError("D requires 0 < core < 1 on this split energy grid")
    grid = Grid(model(boundary, xmin=xmin, core=core, inner=inner, losscone=losscone), ne, nj).geometry(14)
    kernel = Kernel(grid, level, seed)
    h, steps, minimum = evolve(grid, kernel, times=t)
    return Distribution(grid, t, h, steps, minimum)

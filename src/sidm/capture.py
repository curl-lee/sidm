"""Birth into an initially empty bound velocity sphere."""
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .constants import Q0

def capture_source(n_infty: float = 1., sigma_chi: float = 1., s: float = 1.) -> float:
    """Constant number injected per spatial volume, velocity volume and time."""
    if not np.isfinite([n_infty, sigma_chi, s]).all() or n_infty < 0 or sigma_chi < 0 or s <= 0:
        raise ValueError("require finite n_infty, sigma_chi >= 0 and s > 0")
    return Q0 * (n_infty / s)**2 * sigma_chi

def initial_density(v_escape: ArrayLike, time: float, n_infty: float = 1.,
                    sigma_chi: float = 1., s: float = 1.) -> NDArray:
    """Seed number density for an all-space source, no secondary collisions."""
    velocity = np.asarray(v_escape, dtype=float)
    if np.any(~np.isfinite(velocity) | (velocity < 0)) or not np.isfinite(time) or time < 0:
        raise ValueError("finite nonnegative escape speed and age required")
    return (4*np.pi/3) * velocity**3 * time * capture_source(n_infty, sigma_chi, s)

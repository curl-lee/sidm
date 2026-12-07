"""Liouville-focused density for a filled Maxwell bath."""
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erfcx

def bath_density_ratio(y: ArrayLike) -> NDArray:
    """Return n_u/n_infinity at y = Psi/s² for both radial branches."""
    y = np.asarray(y, dtype=float)
    if np.any(~np.isfinite(y) | (y < 0)):
        raise ValueError("finite nonnegative potential required")
    return erfcx(np.sqrt(y)) + 2 * np.sqrt(y / np.pi)

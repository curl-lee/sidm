"""Full-Maxwell-bath yields per bound target, in inverse input time units."""
import numpy as np
from numpy.typing import ArrayLike, NDArray
from .constants import K

def _binding(x: ArrayLike, tau_s: float) -> NDArray:
    energy = np.asarray(x, dtype=float)
    if not np.isfinite(tau_s) or tau_s <= 0 or np.any(~np.isfinite(energy) | (energy < 0)):
        raise ValueError("require finite x >= 0 and tau_s > 0")
    return energy

def self_capture_rate(x: ArrayLike, tau_s: float = 1.) -> NDArray:
    """bu -> bb event rate for x=E/s² and isotropic constant cross section."""
    x = _binding(x, tau_s)
    weak = np.minimum(x, 2e-4)
    series = weak**2 * (.5 + weak * (-1/6 + weak*(1/24-weak/120)))
    return (2*K/tau_s) * np.where(x < 2e-4, series, x+np.expm1(-x))

def ejection_rate(x: ArrayLike, tau_s: float = 1.) -> NDArray:
    """bu -> uu event rate per bound target."""
    energy = _binding(x, tau_s)
    return (2*K/tau_s) * np.exp(-energy)

def net_yield(x: ArrayLike, tau_s: float = 1.) -> NDArray:
    """Signed bound-number yield rate per target, including both branches."""
    energy = _binding(x, tau_s)
    return (2*K/tau_s) * (energy-1)

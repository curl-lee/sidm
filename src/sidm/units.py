"""CGS scales. Supply a mass density and a cross section per unit particle mass."""
from dataclasses import dataclass
from math import isfinite

G_CGS = 6.67430e-8
SOLAR_MASS = 1.98847e33
PARSEC = 3.085677581491367e18
GEV_MASS = 1.7826619216279e-24
AU_CGS = 1.495978707e13
YEAR = 31557600.0

@dataclass(frozen=True)
class Scales:
    rh_cm: float
    tau_s: float
    mean_free_path_cm: float
    mass_unit_g: float
    kappa: float
    eta_g: float

def scales(mass_g: float, density_g_cm3: float, speed_cm_s: float, cross_cm2_g: float) -> Scales:
    """Return influence radius, collision time in seconds, and mass/gravity scales."""
    if not all(isfinite(v) and v > 0 for v in (mass_g, density_g_cm3, speed_cm_s, cross_cm2_g)):
        raise ValueError("positive finite CGS inputs required")
    rh = G_CGS * mass_g / speed_cm_s**2
    mean_free_path = 1 / (density_g_cm3 * cross_cm2_g)
    mass = density_g_cm3 * rh**3
    return Scales(rh, mean_free_path / speed_cm_s, mean_free_path, mass, rh / mean_free_path, mass / mass_g)

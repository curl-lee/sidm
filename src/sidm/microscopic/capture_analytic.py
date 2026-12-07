"""Analytic predictions. Inputs must use one consistent unit system."""
from sidm.units import G_CGS
from sidm.units import SOLAR_MASS
from sidm.units import GEV_MASS
from sidm.units import AU_CGS
import numpy as np
from sidm.capture import capture_source, initial_density
from sidm.background import bath_density_ratio
from scipy.special import erfcx, beta, betainc
from scipy.integrate import quad
G = G_CGS
MSUN = SOLAR_MASS
RSUN = 6.957e10
AU = AU_CGS
YEAR = 31557600.0
GEV_C2 = GEV_MASS

def density_ratio(vesc_over_s):
    a = np.asarray(vesc_over_s) / np.sqrt(2.)
    return bath_density_ratio(a*a)

def probability(V, q, vesc, b=None):
    """Either outgoing label captured; inputs must describe two unbound particles."""
    b = vesc if b is None else b
    V,q = np.broadcast_arrays(np.asarray(V), np.asarray(q))
    B = 2*V*q
    out = np.zeros_like(B, dtype=float)
    np.divide(b*b-V*V-q*q, B, out=out, where=B>0)
    return np.where(B>0, np.clip(1+out,0,1),0.)

def local_number(vesc, s=1., ninf=1., sigma=1.):
    return initial_density(vesc, 1., ninf, sigma, s)

def velocity_source(s=1., ninf=1., sigma=1.):
    return capture_source(ninf, sigma, s)

def local_mass(r, M=MSUN, rho=.4*GEV_C2, sigma_m=1., s=1.5e7):
    return 4/(3*np.pi)*rho*rho*sigma_m*(2*G*M/np.asarray(r))**1.5/s**2

def total_mass(R, Rout, M=MSUN, rho=.4*GEV_C2, sigma_m=1., s=1.5e7):
    return 32/9*rho*rho*sigma_m*(2*G*M)**1.5/s**2*(Rout**1.5-R**1.5)

def finite_integrals(eta):
    """Dimensionless radial integrals for sufficient-energy and exact-apocenter cuts."""
    Ie=beta(1.5,2.5)*(1-betainc(1.5,2.5,eta))
    Ia=quad(lambda z: np.sqrt(z*(1-z))/(1+z),eta,1,epsabs=1e-12)[0]
    return Ie,Ia

def px(x):
    return 1.5*np.sqrt(np.clip(1+np.asarray(x),0,1))

def py(y):
    return 3*np.asarray(y)*np.sqrt(np.clip(1-np.asarray(y)**2,0,1))

def joint_cell_prob(x0,x1,y0,y1):
    """Exact integral of p(x,y) over a rectangle, including boundary cells."""
    def f(x,y): return np.maximum(1+x-y*y,0.)**1.5
    return f(x1,y0)-f(x0,y0)-f(x1,y1)+f(x0,y1)

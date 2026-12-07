"""Number-normalized Kepler orbit occupation with a finite radial source.
Units are self-consistent; defaults use mu=G M=1, Q0=1.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

TWOPI = 2*np.pi

def elements(eps, j, mu=1.):
    eps, j = np.broadcast_arrays(np.asarray(eps, float), np.asarray(j, float))
    a = -mu/(2*eps)
    e = np.sqrt(np.maximum(0, 1-j*j/(mu*a)))
    # Stable pericenter for nearly radial orbits.
    rp = j*j/(mu*(1+e))
    ra = a*(1+e)
    return a, e, rp, ra

def period(eps, mu=1.):
    return TWOPI*mu/(-2*np.asarray(eps))**1.5

def density_of_states(eps, j, mu=1.):
    return 8*np.pi**2*np.asarray(j)*period(eps, mu)

def radial_speed(r, eps, j, mu=1.):
    return np.sqrt(np.maximum(0, 2*(eps+mu/np.asarray(r))-j*j/np.asarray(r)**2))

def source_angles(eps, j, R=.1, L=1., mu=1.):
    """Outgoing mean-anomaly endpoints of the source window, in [0,pi]."""
    eps, j = np.broadcast_arrays(np.asarray(eps, float), np.asarray(j, float))
    a, e, rp, ra = elements(eps, j, mu)
    lo, hi = np.maximum(R, rp), np.minimum(L, ra)
    valid = (eps<0)&(j>=0)&(j<=np.sqrt(mu*a))&(hi>lo)
    esafe = np.maximum(e, 1e-14)
    E0 = np.arccos(np.clip((1-lo/a)/esafe, -1, 1))
    E1 = np.arccos(np.clip((1-hi/a)/esafe, -1, 1))
    E0 = np.where(R<=rp, 0., E0)
    E1 = np.where(L>=ra, np.pi, E1)
    # E-e sin E evaluated by a stable series when E is very small.
    def mean(E):
        series = (1-e)*E+e*E**3*(1/6-E**2/120+E**4/5040-E**6/362880)
        return np.where(E<.03, series, E-e*np.sin(E))
    m0, m1 = mean(E0), mean(E1)
    circular = (e<1e-12)&(eps<0)&(j>=0)&(j<=np.sqrt(mu*a)*(1+1e-14))
    inside = (a>=R)&(a<=L)
    return np.where(circular, 0., np.where(valid,m0,0.)), np.where(circular&inside,np.pi,np.where(valid,m1,0.))

def duty(eps, j, R=.1, L=1., mu=1.):
    m0, m1 = source_angles(eps,j,R,L,mu)
    return (m1-m0)/np.pi

def source_spectrum(eps, j, R=.1, L=1., mu=1., Q0=1.):
    return Q0*density_of_states(eps,j,mu)*duty(eps,j,R,L,mu)

def radial_time_numeric(eps, j, R=0., L=np.inf, mu=1.):
    """Independent adaptive radius integral, using r=lo+(hi-lo)sin²u.
    Uses the factored radial energy equation, not the anomaly primitive.
    """
    a,e,rp,ra = (float(x) for x in elements(eps,j,mu))
    lo, hi = max(R,rp), min(L,ra)
    if hi<=lo: return 0.
    def integrand(u):
        ss,cc=np.sin(u),np.cos(u)
        r=lo+(hi-lo)*ss*ss
        d1=(lo-rp)+(hi-lo)*ss*ss
        d2=(ra-hi)+(hi-lo)*cc*cc
        return 2*(hi-lo)*ss*cc*r/np.sqrt((-2*eps)*d1*d2)
    return quad(integrand,0,np.pi/2,epsabs=3e-11,epsrel=3e-11)[0]

def primitive_phase(theta, m0, m1):
    """Integral of the periodic indicator from 0 to any real theta."""
    theta=np.asarray(theta,float)
    turns=np.floor(theta/TWOPI)
    rem=theta-turns*TWOPI
    width=m1-m0
    return turns*2*width+np.clip(rem-m0,0,width)+np.clip(rem-(TWOPI-m1),0,width)

def finite_f(theta,t,eps,j,R=.1,L=1.,mu=1.,Q0=1.):
    m0,m1=(float(x) for x in source_angles(eps,j,R,L,mu))
    omega=TWOPI/period(eps,mu)
    return Q0/omega*(primitive_phase(theta,m0,m1)-primitive_phase(np.asarray(theta)-omega*t,m0,m1))

def radius_at_phase(theta, eps, j, mu=1.):
    a,e,_,_= (float(x) for x in elements(eps,j,mu))
    shape=np.shape(theta)
    ms=np.mod(np.asarray(theta,float),TWOPI).ravel()
    E=np.array([brentq(lambda u:u-e*np.sin(u)-m,0,TWOPI,xtol=1e-14) for m in ms])
    return (a*(1-e*np.cos(E))).reshape(shape)

def parabolic_time(j,R=.1,L=1.,mu=1.):
    lo=max(R,j*j/(2*mu))
    if lo>=L:return 0.
    def primitive(r):
        u=np.sqrt(2*mu*r-j*j)
        return (u**3/3+j*j*u)/(2*mu**2)
    return primitive(L)-primitive(lo)

def total_source(R=.1,L=1.,mu=1.,Q0=1.):
    return 32*np.pi**2/9*Q0*(2*mu)**1.5*(L**1.5-R**1.5)

def reverse_gain_numeric(v,h=1.,s=1.,n=1.,sigma=1.,order=80):
    """2-D reverse-collision gain quadrature, before the partner angular integral.
    Laguerre variable Delta/s²; Legendre variable cos(v,w).
    """
    from scipy.special import roots_laguerre, roots_legendre
    x,wx=roots_laguerre(96); z,wz=roots_legendre(order)
    w=np.sqrt(2*h-v*v+2*s*s*x)
    angle=np.sum(wz[None,:]/np.sqrt(w[:,None]**2+v*v+2*w[:,None]*v*z[None,:]),axis=1)
    F=n/(2*np.pi*s*s)**1.5
    return 4*np.pi*sigma*F*F*s**4*np.sum(wx*x*w*angle)

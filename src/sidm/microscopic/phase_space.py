"""Kepler orbit source integrated in radius using eccentric anomaly."""
import numpy as np

def orbit_elements(eps,j,mu=1.):
    eps,j=np.broadcast_arrays(np.asarray(eps),np.asarray(j))
    a=-mu/(2*eps)
    ecc=np.sqrt(np.clip(1+2*eps*j*j/mu**2,0,1))
    return a,ecc,a*(1-ecc),a*(1+ecc)

def radial_time(eps,j,R,Rout,mu=1.):
    """One-way time integral dr/|v_r| over source interval; endpoints regularized."""
    eps,j=np.broadcast_arrays(np.asarray(eps,dtype=float),np.asarray(j,dtype=float))
    safe=np.minimum(eps,-1e-200)
    a,e,rp,ra=orbit_elements(safe,j,mu)
    lo=np.maximum(R,rp); hi=np.minimum(Rout,ra)
    valid=(eps<0)&(j>=0)&(j<=mu/np.sqrt(-2*safe))&(hi>lo)
    euse=np.maximum(e,1e-14)
    E0=np.arccos(np.clip((1-lo/a)/euse,-1,1))
    E1=np.arccos(np.clip((1-hi/a)/euse,-1,1))
    out=np.sqrt(a**3/mu)*((E1-E0)-e*(np.sin(E1)-np.sin(E0)))
    return np.where(valid,out,0.)

def global_source(eps,j,R,Rout,mu=1.,K=1.):
    return 16*np.pi**2*K*np.asarray(j)*radial_time(eps,j,R,Rout,mu)

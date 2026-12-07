"""Kepler phase weights and a regularized two-orbit overlap."""
import numpy as np
from .common import TAU,PI,K,A0,rule
from .collision_rates import orbit_bu,orbit_bb_slope

def orbit_geometry(a,e,psi):
    r=a*(1-e*np.cos(psi))
    j=np.sqrt(a*(1-e*e))
    vr=np.sqrt(a)*e*np.sin(psi)/r
    v=np.stack((np.broadcast_to(j/r,np.shape(r)),np.zeros_like(r),vr),axis=-1)
    return r,v,r/a

def radial_cdf(b,a,p):
    a,p=np.broadcast_arrays(a,p);apo=2*a-p
    psi=2*np.arctan2(np.sqrt(np.maximum(b-p,0)),np.sqrt(np.maximum(apo-b,0)))
    e=1-p/a
    diff=np.where(psi<.04,psi**3*(1/6-psi**2/120+psi**4/5040-psi**6/362880),psi-np.sin(psi))
    return np.where(b>=apo,1.,np.where(b<=p,0.,((p/a)*psi+e*diff)/PI))

def duty(E,j,inner,outer):
    a=.5/E
    e=np.sqrt(np.maximum(0,1-j*j/a))
    p=j*j/(1+e)
    mean=radial_cdf(outer,a,p)-radial_cdf(inner,a,p)
    return np.where(e==0,(a>=inner)&(a<=outer),mean)

def average_rates(a,e,n):
    psi,wd=rule(0,TAU,n); r,v,w=orbit_geometry(a,e,psi)
    y=1/r; v2=np.sum(v*v,axis=-1)
    local=K*(2+2*y+v2/3)
    z2=v2/(2*y)
    bb=A0*y**1.5*np.sqrt(2*y)*(.75+.5*z2-z2*z2/20)
    return np.array([np.sum(wd*w*val)/TAU for val in (local,bb)])

def pair_geometry(a1,e1,a2,e2,theta,window=(0.,np.inf)):
    p1,h1=a1*(1-e1),a1*(1+e1)
    p2,h2=a2*(1-e2),a2*(1+e2)
    low,high=max(p1,p2,window[0]),min(h1,h2,window[1])
    if not high>low:raise ValueError('distinct orbits must have an open common interval')
    s,c=np.sin(theta),np.cos(theta)
    r=low+(high-low)*s*s
    # Distances to both turning points without subtracting nearby radii.
    def radial(a,p,h):
        return np.sqrt((low-p+(high-low)*s*s)*(h-high+(high-low)*c*c)/a)/r
    vr1,vr2=radial(a1,p1,h1),radial(a2,p2,h2)
    dr=2*(high-low)*s*c
    pr1=2/(TAU*a1**1.5*vr1);pr2=2/(TAU*a2**1.5*vr2)
    return r,vr1,vr2,dr*pr1*pr2/(4*PI*r*r)

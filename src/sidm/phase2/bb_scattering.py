"""Uniform velocity ball evaporation and independent forward collision integrals."""
import numpy as np
from .common import TAU,PI,leg,rule,direction,scatter,norm2

def benchmark():
    # v_esc=1, n_b=sigma=1. Energies in v_esc^2, event rates in n_b^2 sigma v_esc.
    return np.array([36/35,18/35,6/35,1/3,1/9,2/105])

def fixed_relative(v_fraction):
    z=np.asarray(v_fraction)
    return .75+.5*z*z-z**4/20

def quadrature(order):
    """Direct speeds in both balls; average only the output COM angle analytically."""
    v,wv=rule(0,1,order); c,wc=leg(order)
    hit=energy=geometric=rel_total=0.
    for a,weight_a in zip(v,3*v*v*wv):
        # Evaporation can first occur when the sum of the squared speeds crosses one.
        b0=np.sqrt((1-a)*(1+a))
        for left,right in ((0.,b0),(b0,1.)):
            b,wb=rule(left,right,order)
            ww=weight_a*(3*b*b*wb)
            b=b[:,None]
            allc=np.sqrt(a*a+b*b-2*a*b*c)
            rel_total+=np.sum(ww[:,None]*wc*allc/2)
            if left==0:continue
            cm=np.minimum(1.,np.sqrt(np.maximum(0,a*a+b*b-1))/(a*b))
            angle=cm*c
            rel=np.sqrt(a*a+b*b-2*a*b*angle)
            d=.25*rel*np.sqrt(a*a+b*b+2*a*b*angle)
            m=.5-.25*(a*a+b*b)
            evap=np.maximum(0,1-m/d)
            mass=ww[:,None]*wc*cm/2
            geometric+=np.sum(mass*evap)
            hit+=np.sum(mass*rel*evap)
            energy+=np.sum(mass*rel*evap*(d-m)/2)
    return np.array([rel_total,rel_total/2,hit/2,hit/rel_total,energy/hit,energy/2,geometric])

def direct(draw):
    v=np.cbrt(draw[:,0])[:,None]*direction(2*draw[:,1]-1,TAU*draw[:,2])
    w=np.cbrt(draw[:,3])[:,None]*direction(2*draw[:,4]-1,TAU*draw[:,5])
    one,two,g=scatter(v,w,direction(2*draw[:,6]-1,TAU*draw[:,7]))
    e1=.5*(1-norm2(one));e2=.5*(1-norm2(two))
    unbound=np.maximum(0,-np.minimum(e1,e2))
    evap=unbound>0
    assert not np.any((e1<0)&(e2<0))
    return np.column_stack([g,g*evap,g*unbound,evap]), np.minimum(e1,e2),np.maximum(e1,e2)

def raw_to_metrics(m):
    rel,hit,energy,p=m
    return np.array([rel,rel/2,hit/2,hit/rel,energy/hit,energy/2,p])

"""Kepler capture profiles. All functions use mu=GM=1 and Q0=1 unless noted.

Distances can be expressed in any chosen length unit. Time is then measured
in sqrt(length_unit**3 / mu). Energies used internally are positive bindings.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from scipy.integrate import quad

PI = np.pi
TAU = 2*PI

@lru_cache(None)
def nodes(order):
    """Nodes/weights of a Gauss rule after an endpoint-regularizing sin² map."""
    x, w = roots_legendre(order)
    angle = PI*(x+1)/4
    return np.sin(angle)**2, w*PI/4*np.sin(2*angle)

def intervals(points, lo, hi, order):
    cuts = sorted(set([lo, hi] + [p for p in points if lo < p < hi]))
    x, w = nodes(order)
    return (np.concatenate([a+(b-a)*x for a,b in zip(cuts,cuts[1:])]),
            np.concatenate([(b-a)*w for a,b in zip(cuts,cuts[1:])]))

def positive_mean(psi,e,one_minus_e):
    # E - sin E is evaluated by series near a radial, almost parabolic pericenter.
    small = psi**3*(1/6+psi**2*(-1/120+psi**2*(1/5040-psi**2/362880)))
    return one_minus_e*psi + e*np.where(psi<.04,small,psi-np.sin(psi))

def radial_cdf(b, a, p):
    """Fraction of a full orbit with radius at most b. p is the pericenter."""
    a, p = np.broadcast_arrays(a,p)
    if np.isposinf(b):
        return np.ones_like(a)
    apo = 2*a-p
    psi = 2*np.arctan2(np.sqrt(np.maximum(b-p,0)),np.sqrt(np.maximum(apo-b,0)))
    inner = p/a
    value = positive_mean(psi,1-inner,inner)/PI
    return np.where(b>=apo,1.,np.where(b<=p,0.,value))

def orbit_from_binding(binding,j2):
    a = .5/binding
    e = np.sqrt(np.maximum(0.,1-j2/a))
    p = j2/(1+e)
    return a,p

def occupation(a,p,R,L,H=np.inf):
    a,p=np.broadcast_arrays(a,p)
    crossed=radial_cdf(L,a,p)-radial_cdf(R,a,p)
    # Circular orbits carry an atom at a. The closed window includes both edges.
    duty=np.where(a==p, (R<=a)&(a<=L), crossed)
    return duty*((2*a-p)<=H)

def full_rate(r):
    return 4*PI/3*(2/np.asarray(r))**1.5

def total_rate(R,L,H=np.inf):
    if np.isinf(H):
        return 32*PI**2/9*2**1.5*(L**1.5-R**1.5)
    if H<=R:return 0.
    # Volume of the apocenter-selected velocity ellipsoid / escape sphere.
    return quad(lambda r:4*PI*r*r*full_rate(r)*np.sqrt(1-r/H)/(1+r/H),
                R,min(H,L),epsabs=2e-12,epsrel=2e-12)[0]

def velocity_rate(r,R,L,H=np.inf,order=18):
    """Method V: local velocity-ball integral, split at every turning surface."""
    if r>=H:return 0.
    low=0. if np.isinf(H) else r/(2*H)
    high=min(1.,r/R) if R>0 else 1.
    if high<=low:return 0.
    scales=[b for b in (R,L,H) if b>0 and np.isfinite(b)]
    cuts=[.5]
    for b in scales: cuts.extend((r/b,r/(2*b),r/(r+b)))
    for i,b in enumerate(scales):
        cuts.extend(r/(b+c) for c in scales[i+1:])
    u,wu=intervals(cuts,low,high,order)
    jmax2=2*r*(1-u)
    angles=[np.zeros_like(u),np.ones_like(u)]
    for b in scales:
        jb2=2*b*(1-u*b/r)
        angles.append(np.sqrt(np.clip(1-jb2/jmax2,0,1)))
    edges=np.sort(np.array(angles).T,axis=1)
    x,w=nodes(order)
    left=edges[:,:-1,None];width=np.diff(edges,axis=1)[:,:,None]
    c=left+width*x
    # This measure is uniform in |cos(gamma)|, with both velocity branches.
    a,p=orbit_from_binding(u[:,None,None]/r,jmax2[:,None,None]*(1-c)*(1+c))
    duty=occupation(a,p,R,L,H)
    angular=np.sum(duty*width*w,axis=(1,2))
    return full_rate(r)*1.5*np.sum(wu*np.sqrt(1-u)*angular)

def transfer_rate(r,R,L,H=np.inf,order=28):
    """Method S: independently integrate S*p_r over birth radius and energy.

    The common angular momentum integral is analytic. The logarithmic
    singularities at birth=observation radius and E=1/(r+birth) are split.
    This routine uses neither the local velocity grid nor a duty function.
    """
    if r>=H or H<=R:return 0.
    upper=min(L,H)
    b,wb=intervals([r],R,upper,order)
    x,w=nodes(order)
    Emax=1/np.maximum(r,b)
    Emin=np.zeros_like(b) if np.isinf(H) else np.full_like(b,.5/H)
    # With an apocenter cut, j_min must lie below both local turning limits.
    if np.isfinite(H): Emin=np.maximum(Emin,np.maximum(1/(H+r),1/(H+b)))
    edges=[Emin,Emax,1/(r+b)]
    if np.isfinite(H):edges.append(np.full_like(b,1/H))
    edges=np.sort(np.clip(np.array(edges).T,Emin[:,None],Emax[:,None]),axis=1)
    width=np.diff(edges,axis=1)[:,:,None]
    energy=edges[:,:-1,None]+width*x
    jlow2=0. if np.isinf(H) else np.maximum(0.,2*H*(1-H*energy))
    jr2=2*r*(1-energy*r);jb2=2*b[:,None,None]*(1-energy*b[:,None,None])
    lesser=np.maximum(0,np.minimum(jr2,jb2)-jlow2)
    # Difference factored rather than subtracting two nearly equal radii.
    difference=2*abs(r-b[:,None,None])*abs(1-energy*(r+b[:,None,None]))
    active=(lesser>0)&(width>0)
    denom=np.sqrt(np.where(active,difference,1.))
    # asinh(sqrt((j_<²-j_low²)/|j_r²-j_b²|)) is the exact integral.
    kernel=np.arcsinh(np.sqrt(lesser)/denom)
    integrated=np.sum(width*w*kernel*(2*energy)**1.5/TAU,axis=(1,2))
    return 8*PI/r*np.sum(wb*b*integrated)

def orbit_mass(R,L,H=np.inf,inside=np.inf,order=28):
    """Independent S integral in (a,pericenter); optionally weight by P(<r)."""
    if H<=R:return 0.
    scales=[R,L]+([H] if np.isfinite(H) else [])+([inside] if np.isfinite(inside) else [])
    cuts=[k for z in scales for k in [z/2,z]]+[(b+c)/2 for b in scales for c in scales]
    # z=a/(a+L), with the endpoint z=1 representing infinity.
    z,wz=intervals([k/(k+L) for k in cuts],R/(R+2*L),1. if np.isinf(H) else H/(L+H),order)
    a=L*z/(1-z);wa=wz*L/(1-z)**2
    lo=np.zeros_like(a) if np.isinf(H) else np.maximum(0,2*a-H)
    hi=np.minimum(np.minimum(a,L),2*a-R)
    if np.isfinite(inside):hi=np.minimum(hi,inside)
    hi=np.maximum(hi,lo)
    boundaries=[lo,hi]
    for b in scales:
        boundaries.extend([np.clip(b,lo,hi),np.clip(2*a-b,lo,hi)])
    edges=np.sort(np.array(boundaries).T,axis=1);width=np.diff(edges,axis=1)[:,:,None]
    x,w=nodes(order);p=edges[:,:-1,None]+width*x
    av=a[:,None,None]
    value=(1-p/av)*(radial_cdf(L,av,p)-radial_cdf(R,av,p))*radial_cdf(inside,av,p)
    integral=np.sum(value*width*w,axis=(1,2))
    return 8*PI**3*np.sum(wa*integral/np.sqrt(a))

def density_mass(R,L,H=np.inf,order=18):
    """Integrate the *spatially reconstructed* rate across its whole support."""
    hi=1. if np.isinf(H) else H/(L+H)
    z,w=intervals([R/(L+R),.5],0.,hi,order)
    r=L*z/(1-z)
    v=np.array([velocity_rate(b,R,L,H,order=order) for b in r])
    return np.sum(w*(4*PI*r*r*L/(1-z)**2)*v)

def source_state(radius,speed_fraction,cosine):
    """Current/birth radius, v/vesc and signed vr/v -> orbit and signed phase."""
    z=speed_fraction
    a=radius/(2*(1-z)*(1+z))
    j2=2*radius*z*z*(1-cosine)*(1+cosine)
    ecc_cos=2*z*z-1
    ecc_sin=2*z*cosine*np.sqrt((1-z)*(1+z))
    e=np.hypot(ecc_cos,ecc_sin)
    p=j2/(1+e)
    psi=np.arctan2(ecc_sin,ecc_cos)
    phase=np.sign(psi)*positive_mean(abs(psi),e,p/a)
    circular=(cosine==0)&(z==np.sqrt(.5))
    return np.where(circular,radius,a),np.where(circular,radius,p),np.where(circular,0.,phase)

def radius_from_mean(mean,a,p):
    """Safeguarded monotone Newton for |M|<=pi, including nearly radial states."""
    magnitude=np.abs(mean)
    residual=np.fmod(magnitude,TAU)
    target=np.minimum(residual,TAU-residual)
    target,d=np.broadcast_arrays(target,p/a)
    e=1-d
    # Each candidate is an upper bracket. The cubic bound also works when
    # the orbit is nearly radial and mean anomaly tends to zero.
    linear=np.divide(target,d,out=np.full_like(target,np.inf),where=d>0)
    cubic=np.cbrt(np.divide(1.5*PI**2*target,e,out=np.full_like(target,np.inf),where=e>0))
    psi=np.minimum(np.minimum(PI,target+e),np.minimum(linear,cubic))
    for _ in range(48):
        f=positive_mean(psi,e,d)-target
        slope=d+2*e*np.sin(.5*psi)**2
        step=np.divide(f,slope,out=np.zeros_like(psi),where=slope>0)
        psi=psi-step
        if np.all(np.abs(step)<=8*np.finfo(float).eps*np.abs(psi)):break
    return p+2*(a-p)*np.sin(.5*psi)**2

def window_primitive(phase,mlo,mhi):
    """Odd primitive of an even periodic source indicator (signed angles)."""
    q,rem=np.divmod(abs(phase),TAU)
    width=mhi-mlo
    val=q*2*width+np.clip(rem-mlo,0,width)+np.clip(rem-(TAU-mhi),0,width)
    return np.copysign(val,phase)

def backward_values(radius,z,cosine,time,R,L,H=np.inf):
    """Return Q(-t)/Q0 and f/(t Q0) at an Eulerian point."""
    a,p,phase=source_state(radius,z,cosine)
    width=time/a**1.5
    bound=(2*a-p)<=H
    source_here=np.asarray((radius>=R)&(radius<=L)&bound,dtype=float)
    if time==0:return source_here,source_here.copy()
    birth_r=radius_from_mean(phase-width,a,p)
    growth=((birth_r>=R)&(birth_r<=L)&bound).astype(float)
    mlo=PI*radial_cdf(R,a,p); mhi=PI*radial_cdf(L,a,p)
    overlap=window_primitive(phase,mlo,mhi)-window_primitive(phase-width,mlo,mhi)
    circular=(p==a)
    return np.where(circular,source_here,growth), np.where(circular,source_here,bound*overlap/width)

def front(R,L,time):
    travel=1.5*np.sqrt(2)*time
    return max(0,R**1.5-travel)**(2/3),(L**1.5+travel)**(2/3)

"""Finite-age shell counts from invariant cells and periodic phase-window intersections."""
import numpy as np
from .experiments import emit
from .radial import PI, radial_cdf, total_rate, orbit_mass
from .raw_collision import sample, summarize, R, L

def intersect(ends_birth, ends_observed, cycles):
    """Intersection length on a circle of circumference 1; positive phase advances."""
    s = cycles - np.rint(cycles)
    answer = np.zeros_like(s)
    for blo, bhi in ends_birth:
        for olo, ohi in ends_observed:
            for turn in (-1, 0, 1):
                lo = np.maximum(blo + s + turn, olo)
                hi = np.minimum(bhi + s + turn, ohi)
                answer += np.maximum(hi - lo, 0.)
    return answer

def windows(lo, hi, a, p):
    c0 = .5*radial_cdf(lo, a, p)
    c1 = .5*radial_cdf(hi, a, p)
    return ((c0, c1), (-c1, -c0))

def projected_samples(draw, H):
    # The variable z maps an unbounded semimajor axis onto [z0,1).
    z0 = R/(R+2*L)
    z1 = H/(H+L) if np.isfinite(H) else 1.
    z = z0 + (z1-z0)*draw[:,0]
    a = L*z/(1-z)
    p0 = np.maximum(0., 2*a-H)
    p1 = np.minimum.reduce([a, np.full_like(a,L), 2*a-R])
    width = np.maximum(p1-p0, 0.)
    p = p0 + width*draw[:,1]
    # Zero width at an empty orbit cell already kills its contribution.
    # Q0=1/pi^2 in the raw collision normalization.
    weight = 8*PI*(1-p/a)/np.sqrt(a) * width * (z1-z0)*L/(1-z)**2
    birth = windows(R,L,a,p)
    since = 1/a**1.5
    result = {}
    for lo,hi in ((.35,.61), (1.,1.55), (1.55,2.5)):
        target = windows(lo,hi,a,p)
        for age in (.1,1.,10.,100.):
            for kind,cycles in (('cohort',age*since), ('acc',age*since*draw[:,2])):
                length = intersect(birth,target,cycles)
                result[kind,age,lo,hi] = weight*length
    return result

def run():
    rows=[]
    for H in (np.inf,2.):
        groups={}
        for rep in range(10):
            draw=sample(rep,16,3,328)
            for key,values in projected_samples(draw,H).items():
                for power in (13,16):
                    groups.setdefault((*key,power),[]).append(values[:2**power].mean())
        for (kind,age,lo,hi,power),values in groups.items():
            mean,se=summarize(values)
            rows.append(dict(kind=kind,age=age,H=H,lo=lo,hi=hi,level=power,rate=mean,se=se))
    emit('finite_projection',rows)

def outer_cutoff():
    rows=[]
    all_rate=total_rate(R,L)
    # 4*pi*r^2 times the analytic r^-4 coefficient integrated from cutoff to infinity.
    tail_constant=4*PI*(6*PI/5)*np.sqrt(2)*(L**2.5-R**2.5)
    for radius in (5.,10.,30.,100.,300.,1000.,3000.):
        missing=all_rate-orbit_mass(R,L,inside=radius,order=48)
        rows.append(dict(outer_radius=radius,missing_fraction=missing/all_rate,
                         predicted_fraction=tail_constant/(radius*all_rate),
                         tail_ratio=radius*missing/tail_constant))
    emit('outer_cutoff',rows)
if __name__=='__main__':
    run()
    outer_cutoff()

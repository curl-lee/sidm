"""Finite-age enclosed fractions with the same apocenter selection at birth."""
import numpy as np
from .finite_age import REPEATS, RATIOS, LEVELS, samples
from .radial import (TAU, total_rate, orbit_mass, source_state, radius_from_mean,
                    backward_values)
from .experiments import emit

def selected():
    R,L=.02,1.
    choices=(np.inf,1.,2.)
    accepts={h:total_rate(R,L,h)/total_rate(R,L) for h in choices}
    averages={(h,b):orbit_mass(R,L,h,inside=b,order=32)/total_rate(R,L,h)
              for h in choices for b in (.5,1.,2.)}
    estimates={}
    for rep in range(REPEATS):
        u=samples(rep,max(LEVELS),4,55)
        r0=(R**1.5+(L**1.5-R**1.5)*u[:,0])**(2/3)
        a,p,phase=source_state(r0,np.cbrt(u[:,1]),2*u[:,2]-1)
        for age in RATIOS:
            obs=radius_from_mean(phase+a**(-1.5)*TAU*age*u[:,3],a,p)
            for h in choices:
                keep=2*a-p<=h
                for b in (.5,1.,2.):
                    count=keep&(obs<b)
                    for n in LEVELS:
                        # Normalize by the independently integrated selected birth rate.
                        estimates.setdefault((age,h,b,n),[]).append(count[:2**n].mean()/accepts[h])
    rows=[]
    for (age,h,b,n),replicates in estimates.items():
        rows.append(dict(age=age,H=h,r=b,level=n,acceptance=accepts[h],
                         accumulated_fraction=np.mean(replicates),se=np.std(replicates,ddof=1)/np.sqrt(REPEATS),
                         phase_mean=averages[h,b]))
    emit('selected_age',rows)

def outer_bin():
    # More phase points for an independent check of the narrow outer cohort.
    R,L=.02,1.;lo,hi=10**.3,10**.4
    rows=[];batch={}
    for rep in range(16):
        u=samples(rep,18,3,66)
        r0=(R**1.5+(L**1.5-R**1.5)*u[:,0])**(2/3)
        a,p,phase=source_state(r0,np.cbrt(u[:,1]),2*u[:,2]-1)
        r=radius_from_mean(phase+TAU/a**1.5,a,p)
        v=samples(rep,18,3,77)
        obs=(lo**1.5+(hi**1.5-lo**1.5)*v[:,0])**(2/3)
        growth,_=backward_values(obs,np.cbrt(v[:,1]),2*v[:,2]-1,TAU,R,L)
        for n in (14,16,18):
            batch.setdefault((n,'forward'),[]).append(((r[:2**n]>=lo)&(r[:2**n]<hi)).mean())
            batch.setdefault((n,'backward'),[]).append(growth[:2**n].mean()*total_rate(lo,hi)/total_rate(R,L))
    for (n,method),values in batch.items():
        rows.append(dict(level=n,replicates=16,method=method,lo=lo,hi=hi,age=1.,
                         fraction=np.mean(values),se=np.std(values,ddof=1)/4))
    emit('outer_bin_check',rows)
if __name__=='__main__':
    selected()
    outer_bin()

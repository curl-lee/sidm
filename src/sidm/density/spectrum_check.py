"""Compare energy injection independently at birth and in orbital variables."""
import numpy as np
from .radial import PI, TAU, intervals, radial_cdf, window_primitive
from .experiments import emit

def calculate():
    R,L=.02,1.
    rows=[]
    for n in [12,24,48]:
        for E in np.geomspace(.008,48,81):
            b,wb=intervals([],R,min(L,1/E),n)
            local=16*PI**2*np.sum(wb*b*b*np.sqrt(2*(1/b-E)))
            a=.5/E
            p,wp=intervals([R,2*a-L],0.,min(a,L,2*a-R),n)
            F=radial_cdf(L,a,p)-radial_cdf(R,a,p)
            orbital=8*PI**2*(TAU*a**1.5)*np.sum(wp*(1-2*E*p)*F)
            rows.append(dict(binding=E,order=n,local=local,orbital=orbital,relative=orbital/local-1))
    emit('injection_energy',rows)
    e=.7
    mlo=PI*radial_cdf(R,1.,1-e);mhi=PI*radial_cdf(L,1.,1-e)
    phase=np.linspace(0,TAU,241)
    rows=[]
    for age in [.1,1.,1.25,10.,10.25,100.]:
        vals=(window_primitive(phase,mlo,mhi)-window_primitive(phase-age*TAU,mlo,mhi))/(age*TAU)
        for theta,occ in zip(phase,vals):
            rows.append(dict(t_over_Tr=age,phase_cycles=theta/TAU,occupation=occ,duty=(mhi-mlo)/PI))
    emit('one_orbit',rows)
if __name__=='__main__':calculate()

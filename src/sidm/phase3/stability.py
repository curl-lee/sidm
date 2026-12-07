"""Linearized relaxation near the solution and influence of flagged mother cells."""
import numpy as np
from scipy.linalg import eigvals
from .analyze import read,grid_for,rowsave
from .collision_operator import Kernel
def run():
    spectrum=[];feed=[]
    for name in 'ABC':
        d=read(name+'_main');gr=grid_for(d).orbit_measure(14);ker=Kernel(gr,21,3041)
        op,_,_=ker.system(range(6));h=d['hs'][-1];H=d['H'];rhs=lambda v:op@ker.monomials(v)
        J=np.stack([(rhs(h+v)-rhs(h-v))/2 for v in np.eye(gr.n)],axis=1)
        ev=eigvals(J);lead=ev[np.argmax(ev.real)]
        spectrum.append(dict(model=name,T=100,max_real=lead.real,imaginary=lead.imag,fastest_decay=-min(ev.real),
                positive_growth_modes=np.sum(ev.real>1e-9),L1_field=sum(abs(rhs(h))*H)))
        for it in [10,14,20,27]:
            v=d['hs'][it];N=v*H;r=ker.channel_rates(v)
            for kap in [.000001,.001,.01,.1]:
                for limit in [.01,.1,1]:
                    bad=kap*d['p_over_kappa'][it]>limit;valid=~bad;w=v.copy();w[bad]=0
                    total=r[:,0].sum();rate=ker.channel_rates(w)[:,0].sum()
                    dep=sum(np.abs((rhs(v)-rhs(w))[valid])*H[valid])
                    feed.append(dict(model=name,T=d['times'][it],kappa=kap,threshold=limit,
                                     invalid_mass_frac=N[bad].sum()/N.sum(),event_frac_flagged_parents=(total-rate)/total,
                                     net_derivative_L1_into_unflagged=dep,relative_to_all_events=dep/total))
    rowsave('linear_stability',spectrum);rowsave('flagged_feedback',feed)
if __name__=='__main__':run()

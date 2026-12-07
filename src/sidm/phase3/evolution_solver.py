"""Positive SSPRK3 evolution, optional DOP853 and energy-only comparison."""
import numpy as np
from scipy.integrate import solve_ivp
from .phase_space import K,F0,Q0
TIMES=np.unique(np.r_[0.,np.geomspace(.0001,.1,10),.3,.5,.7,1.,1.5,2.,3.,5.,7.,10.,15.,20.,30.,40.,60.,80.,100.])
CASES=((0,),(0,1),(0,1,2,3),(0,4,5),tuple(range(6)))
def evolve(grid,kernel,case=4,times=TIMES,initial='empty',cfl=.68,maxstep=.5,energy_only=False,method='SSP',integrate_events=False):
    inds=CASES[case];op,lin,bb=kernel.system(inds);H=grid.H
    if isinstance(initial, str):
        if initial == "empty":
            h = np.zeros(grid.n)
        elif initial == "hot":
            h = 1.8 + .45*np.sin(2*grid.meanE)*np.tile(np.linspace(-1,1,grid.nj),grid.ne)
        elif initial == "thermal":
            h = np.ones(grid.n)
        else:
            raise ValueError("unknown initial distribution")
    else:
        h = np.asarray(initial, dtype=float)
        if h.shape != (grid.n,) or not np.isfinite(h).all() or np.any(h < 0):
            raise ValueError("initial occupation requires one finite nonnegative value per cell")
    def rhs(h):
        dh=op@kernel.monomials(h)
        if energy_only:
            grouped=(dh*H).reshape(grid.ne,grid.nj).sum(1)/H.reshape(grid.ne,grid.nj).sum(1)
            return np.repeat(grouped,grid.nj)
        return dh
    if method=='DOP853':
        if integrate_events:raise ValueError('stage integral requires SSPRK3')
        sol=solve_ivp(lambda t,h:rhs(h),(0,times[-1]),h,method=method,t_eval=times,rtol=2e-9,atol=2e-12)
        if not sol.success:raise RuntimeError(sol.message)
        return sol.y.T,sol.nfev,sol.y.min()
    out=[];t=0.;steps=0;min_seen=h.min()
    if integrate_events:integral=np.zeros(kernel.nc);snapshots=[]
    for stop in times:
        while t<stop-2e-14*max(1,stop):
            maxloss=(lin+bb@h).max()
            dt=min(maxstep,stop-t,cfl/maxloss if maxloss>0 else maxstep)
            while True:
                k1=h+dt*rhs(h)
                if k1.min()>=0:
                    k2=.75*h+.25*(k1+dt*rhs(k1))
                    if k2.min()>=0:
                        new=(h+2*(k2+dt*rhs(k2)))/3
                        if new.min()>=0:break
                dt/=2
                if dt<1e-15:raise FloatingPointError('positivity step failed')
            if integrate_events:
                integral+=dt/6*(kernel.monomials(h)+kernel.monomials(k1)+4*kernel.monomials(k2))
            h=new;t+=dt;steps+=1;min_seen=min(min_seen,h.min(),k1.min(),k2.min())
        out.append(h.copy())
        if integrate_events:snapshots.append(np.stack([v@integral for v in kernel.diags]))
    result=(np.array(out),steps,min_seen)
    return (*result,np.array(snapshots)) if integrate_events else result

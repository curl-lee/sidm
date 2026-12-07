import argparse,json,time
import numpy as np
from .phase_space import Grid,model,DATA,F0,Q0,K,PI
from .collision_operator import Kernel,CH,MET
from .evolution_solver import evolve,TIMES,CASES
from .diagnostics import radial_channels,fly_depth,actual_bath
def one(name,tag,ne,nj,level,xmin=.004,core=.5,inner=.5,seed=3041,extras=False,losscone=True):
    started=time.time()
    grid=Grid(model(name,xmin=xmin,core=core,inner=inner,losscone=losscone),ne,nj).geometry(14)
    kernel=Kernel(grid,level,seed);H=grid.H
    def run(case=4,**kw):return evolve(grid,kernel,case,**kw)
    hs,steps,minimum=run();N=hs*H;op,lin,bb=kernel.system(CASES[4])
    z=np.array([kernel.monomials(h) for h in hs]);dN=(op@z.T).T*H
    binds=N@grid.meanE;rates=np.array([kernel.channel_rates(h) for h in hs])
    geo=grid.geo
    moments=np.einsum('rki,ti->trk',geo[:,:4,:],hs)
    actual_free=np.array([actual_bath(grid,r) for r in grid.radius])
    incidence=lin+(bb@hs.T).T
    shellN=hs@grid.orad.T
    dp=grid.period*incidence
    defect=dN@grid.meanE-(rates[:,:,4]-rates[:,:,5:8].sum(2)).sum(1)
    nd=dN.sum(1)-((rates[:,0,0]-rates[:,1,0]+rates[:,3,0]-rates[:,4,0])-rates[:,:,1:4].sum((1,2)))
    scalar=dict(model=name,ne=ne,nj=nj,level=level,seed=seed,xmin=xmin,core=core,inner=inner,losscone=losscone,
          seconds=time.time()-started,stored_columns=kernel.nc,nnz=sum(k.nnz for k in kernel.ops),
          steps=steps,min_all_stages=float(minimum),max_number_defect=float(max(abs(nd))),
          total_source=float(rates[0,0,0]),source_retain=float(dN[0].sum()),mass_T100=float(N[-1].sum()),
          d_f_final=float(abs(dN[-1]).sum()/N[-1].sum()),max_energy_remap=float(max(abs(defect))),
          balance_thermal=float(abs((op@kernel.monomials(np.ones(grid.n)))*H).sum()),
          max_shell_normalization=float(np.max(abs(grid.orad.sum(0)/H-1))))
    payload=dict(times=TIMES,hs=hs,H=H,volume=grid.phasevol,meanE=grid.meanE,meanJ2=grid.l2mean,source=grid.source,
           xe=grid.xe,ue=grid.ue,re=grid.re,r=grid.radius,nu=actual_free,vol=grid.vol,geo=geo,orad=grid.orad,
           deep=grid.deep,period=grid.period,dN=dN,rates=rates,incidence=incidence,p_over_kappa=dp,
           moments=moments,shellN=shellN,energy_remap=defect,number_defect=nd,labels=CH,metrics=MET)
    if extras:
        for case in range(4):
            v,steps_c,_=run(case);payload['case'+str(case)]=v
        payload['energy_only']=run(energy_only=True)[0]
        payload['hot']=run(initial='hot')[0] if name=='A' else np.empty(0)
        payload['regional']=radial_channels(grid,hs,min(level,18))
        payload['fly_over_kappa']=fly_depth(grid,hs)
        if name=='A':
            first=np.array([kernel.ops[i]@kernel.monomials(np.ones(grid.n)) for i in range(6)])
            payload['eq_residual_groups']=np.array([first[0]+first[1],first[3]+first[4],first[2],first[5]])
            # Short-time errors of the complete discrete polynomial against the numerical trajectory.
            T=np.array([.002,.004,.008,.016,.032,.064])
            sol=run(times=T,method='DOP853')[0];zero=np.zeros(grid.n)
            rhs=lambda h:op@kernel.monomials(h)
            q=rhs(zero);a=(rhs(q)-rhs(-q))/2
            b=(rhs(q)+rhs(-q))/2-q
            l2=(rhs(a)-rhs(-a))/2
            orders=[]
            for t,h in zip(T,sol):
                f1=q*t;f2=f1+a*t*t/2;f3=f2+(l2+2*b)*t**3/6
                orders.append([sum(abs((h-f)*H))/H.sum() for f in [f1,f2,f3]])
            payload.update(taylor_t=T,taylor_error=orders,second_coeff=a,discrete_source=q,
                           time_fine=run(cfl=.34,maxstep=.25)[0],
                           rk_independent=run(times=np.array([.1,1.,3.,10.]),method='DOP853')[0])
    payload['metadata']=json.dumps(scalar)
    np.savez_compressed(DATA/(tag+'.npz'),**payload)
    print(tag,scalar,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('tag');ap.add_argument('ne',type=int);ap.add_argument('nj',type=int)
    ap.add_argument('level',type=int);ap.add_argument('--xmin',type=float,default=.004)
    ap.add_argument('--inner',type=float,default=.5);ap.add_argument('--core',type=float,default=.5)
    ap.add_argument('--seed',type=int,default=3041);ap.add_argument('--extras',action='store_true')
    ap.add_argument('--isotropic-bath',action='store_true')
    a=vars(ap.parse_args());a['losscone']=not a.pop('isotropic_bath');one(**a)

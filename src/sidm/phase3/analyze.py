"""Time, radial, threshold and resolution diagnostics from the integrated occupations."""
import csv,json
import numpy as np
from scipy.stats import linregress
from .phase_space import DATA,Grid,model,PI,F0,Q0,K,rule,kepler_times
from .collision_operator import Kernel
from .evolution_solver import evolve
from .diagnostics import actual_bath
def rowsave(tag,rows):
    with (DATA/(tag+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(tag):
    with np.load(DATA/(tag+'.npz')) as f:return {k:f[k] for k in f}
def at_time(ts,ys,t):
    if t>=ts[-1]:return ys[-1]
    k=max(1,np.searchsorted(ts,t));fr=(t-ts[k-1])/(ts[k]-ts[k-1])
    return (1-fr)*ys[k-1]+fr*ys[k]
def grid_for(d):
    m=json.loads(str(d['metadata']))
    return Grid(model(m['model'],xmin=m['xmin'],inner=m['inner'],core=m['core'],losscone=m['losscone']),m['ne'],m['nj'])
def cumulative(re,sh,r):
    """Exact spherical-shell result for constant bin density; can accept vector r."""
    return np.sum(sh*np.clip((np.asarray(r)[...,None]**3-re[:-1]**3)/np.diff(re**3),0,1),axis=-1)
def root_between(r,v,limits):
    keep=(r>=limits[0])&(r<=limits[1]);r,v=r[keep],v[keep]
    root=[]
    for j in np.flatnonzero(v[1:]*v[:-1]<=0):
        if v[j+1]!=v[j]:root.append(np.exp(np.log(r[j])-v[j]*np.log(r[j+1]/r[j])/(v[j+1]-v[j])))
    return root
def history():
    tables=[];fits=[];bound=[];regions=[];compare=[]
    for tag in ['A_main','B_main','C_main','A_fine','B_fine','C_fine','A_deeper','C_iso','B_cutlarge','B_cutsmall','B_cut025','B_cut006','B_match025','B_match0016','D035','D070']:
        d=read(tag);gr=grid_for(d);t=d['times'];hs=d['hs'];N=hs*d['H'];r=d['r'];vol=d['vol'];re=d['re'];E=d['meanE']
        h0=d['H'];mom=d['moments'];coll=d['rates'];deep=d['deep'];mt=N.sum(1);et=N@E
        dh=d['dN']/h0
        dens=mom[:,:,0];edens=mom[:,:,3];dendot=dh@d['geo'][:,0,:].T
        crit=[];angular=[];K_ref=.000001
        sl=(-np.gradient(np.log(np.maximum(dens,1e-260)),np.log(r),axis=1))
        for i in range(1,len(t)):
            n=mt[i];eit=et[i];dn=d['dN'][i];ss=d['shellN'][i]
            hbar=N[i].reshape(gr.ne,gr.nj).sum(1)/h0.reshape(gr.ne,gr.nj).sum(1)
            spread=sum(abs(hs[i]-np.repeat(hbar,gr.nj))*h0)/n
            def atR(arr,R=1):return np.interp(np.log(R),np.log(r),arr)
            meanx=edens[i]/np.maximum(dens[i],1e-99)
            roots=root_between(r,meanx-1,(gr.m.win_low,gr.m.win_high))
            crit.append(roots[0] if roots else np.nan);angular.append(spread)
            midx=np.searchsorted(np.cumsum(ss),n/2);prev=ss[:midx].sum()
            r50=(re[midx]**3+(n*.5-prev)/ss[midx]*(re[midx+1]**3-re[midx]**3))**(1/3)
            rates=coll[i];l1=sum(abs(dn))/n
            prob=d['p_over_kappa'][i]
            row=dict(tag=tag,T=t[i],N=n,binding=eit,meanE=eit/n,Ndeep=sum(N[i,deep]),Nweak=sum(N[i,~deep]),
                     Nwithin1=cumulative(re,ss,1.),NoutsideW=n-cumulative(re,ss,gr.m.win_high)+cumulative(re,ss,gr.m.win_low),
                     R50=r50,Df=l1,Drho=sum(abs(dendot[i])*vol)/n,DE=abs(dn@E)/eit,
                     E_remap=d['energy_remap'][i],R_meanE1=crit[-1],rho1=atR(dens[i]),ratio1=atR(dens[i]/d['nu']),
                     max_ratio=max(dens[i]/d['nu']),beta1=1-atR(mom[i,:,2])/(2*atR(mom[i,:,1])),
                     angular_L1=spread,Nder=sum(dn),maxPcoef=prob.max(),meanPcoef=N[i]@prob/n,
                     sigma_orbit_weighted=n/(N[i]@d['incidence'][i]),T_period_unmixed=sum(N[i][d['period']*K_ref>t[i]])/n,
                     inward=rates[:,1].sum(),outer=rates[:,2].sum(),cut=rates[:,3].sum(),bathN=rates[:,12].sum(),
                     bathE=rates[:,13].sum(),positiveProduced=rates[:,14].sum(),positiveInward=rates[:,15].sum())
            for j,k in enumerate(d['labels']):row[str(k)]=rates[j,0]
            if 'energy_only' in d:
                alt=d['energy_only'][i]*h0;row['energyOnlyMass']=alt.sum()/n-1
                row['energyOnlyL1']=sum(abs(alt-N[i]))/n
                row['energyOnlyRhoL1']=sum(abs(d['geo'][:,0,:]@(d['energy_only'][i]-hs[i]))*vol)/n
            else:row.update(energyOnlyMass=np.nan,energyOnlyL1=np.nan,energyOnlyRhoL1=np.nan)
            tables.append(row)
            if tag in ['A_main','B_main','C_main']:
                for kap in [1e-6,.001,.01,.1]:
                    pp=kap*prob
                    bound.append(dict(tag=tag,T=t[i],kappa=kap,frac_P001=sum(N[i,pp>.01])/n,
                        frac_P01=sum(N[i,pp>.1])/n,frac_P1=sum(N[i,pp>1])/n,
                        frac_period_exceeds_age=sum(N[i,kap*d['period']>t[i]])/n,
                        source_fraction_period_exceeds_age=sum(d['dN'][0][kap*d['period']>t[i]])/sum(d['dN'][0]),
                        fly_opacity=kap*d['fly_over_kappa'][i]))
            if t[i] in [.001,.1,1,10,100]:
                for low,high in ([(.55,1.),(1.15,3.55)] if gr.m.name=='A' else
                                 [(.05,.25),(.42,1.55),(2.4,5.5)]):
                    keep=(r>=low)&(r<=high)&(dens[i]>0)
                    if keep.sum()<3:continue
                    reg=linregress(np.log(r[keep]),np.log(dens[i,keep]));fits.append(dict(tag=tag,T=t[i],low=low,high=high,
                            n=sum(keep),slope=-reg.slope,regression_se=reg.stderr,max_log_residual=max(abs(np.log(dens[i,keep])-reg.intercept-reg.slope*np.log(r[keep])))))
        if 'regional' in d:
            ra=d['regional'];rd=ra[:,:,:,0];bi=rd[:,:,1:4].sum(2);bb=2*rd[:,:,4:6].sum(2)
            local=rd[:,:,3]-rd[:,:,1]
            shellheat=np.cumsum(vol*(dh@d['geo'][:,3,:].T-ra[:,:,:,4].sum(2)),axis=1)
            # Occupation-weighted probability coefficient inside each radial shell.
            P_local=np.divide((N*d['p_over_kappa'])@(d['orad']/h0).T,d['shellN'],out=np.zeros_like(dens),where=d['shellN']>0)
            np.savez_compressed(DATA/(tag[0]+'_maps.npz'),alpha=sl,P_local=P_local,mechanical_lum=shellheat,
                ratio=dens/d['nu'],nu_bu=np.divide(bi,dens,out=np.zeros_like(bi),where=dens>0),
                nu_bb=np.divide(bb,dens,out=np.zeros_like(bb),where=dens>0),
                local_net=local,evaporation=rd[:,:,4],crossing_Ex=crit,angular_L1=angular)
            for i in [10,14,20,-1]:
                for ir in np.flatnonzero((r>=gr.m.win_low)&(r<=gr.m.win_high)):
                    regions.append(dict(model=tag[0],T=t[i],R=r[ir],nuBU=bi[i,ir]/dens[i,ir],nuBB=bb[i,ir]/dens[i,ir],
                                     localNet=local[i,ir],meanE=edens[i,ir]/dens[i,ir],
                                     beta=1-mom[i,ir,2]/(2*mom[i,ir,1]),alpha=sl[i,ir]))
    rowsave('history',tables);rowsave('powerlaw_fits',fits);rowsave('validity',bound);rowsave('regional_summary',regions)
def mc_comparison():
    rows=[]
    for name in 'AB':
        gr=Grid(model(name),24,9);gr.re=np.sort(np.unique(np.r_[gr.re,1.]));gr.orbit_measure(14)
        ker=Kernel(gr,21,3041);sub=gr.orad[gr.re[1:]<=1].sum(0)
        for typ in ['base','fine']:
            q=read('particles_'+name+'_'+typ);times=q['times'];h=evolve(gr,ker,times=times)[0];N=h*gr.H
            det=np.stack((N.sum(1),N@gr.meanE,N@gr.deep,N@gr.l2mean,h@sub),axis=1)
            for j,t in enumerate(times):
                for k,kind in enumerate(['N','binding','Ndeep','J2','Nwithin1']):
                    y=q['mean'][j,k];se=q['se'][j,k];v=det[j,k]
                    rows.append(dict(model=name,level=typ,T=t,quantity=kind,det=v,MC=y,se=se,
                          relative=(y-v)/v,z=(y-v)/se,dt=q['dt'],weight=q['particle_weight'],maxprob=q['max_probability']))
    rowsave('mc_comparison',rows)
def precursors():
    d=read('A_main');gr=grid_for(d);r=np.geomspace(.53,3.8,28)
    A=np.array([gr.at_r(z,60)[0] for z in r])
    sq=A@d['discrete_source'];co=(A@d['second_coeff'])/(2*sq);ct=K*(2/(5*r)-1)
    rowsave('short_radial',[dict(R=z,order1=q,order1_exact=Q0*4*PI/3*(2/z)**1.5,order2_over_1=v,exact=w) for z,q,v,w in zip(r,sq,co,ct)])
    # First-passage times of isotropic Q0 seed daughters in the geometry of C; selection weights for a complete bath.
    from scipy.stats import qmc
    u=qmc.Sobol(3,scramble=True,seed=78382).random_base2(19);g=Grid(model('C'),24,9)
    r=(.35**1.5+(2**1.5-.35**1.5)*u[:,0])**(2/3);v=np.sqrt(2/r)*np.cbrt(u[:,1]);ct=2*u[:,2]-1
    x=1/r-v*v/2;ll=r*r*v*v*(1-ct*ct);idx=g.classify_invariants(x,ll,ct*v)
    t0=kepler_times(x,ll,r);a=kepler_times(x,ll,.02);b=kepler_times(x,ll,8);half=PI*(.5/x)**1.5
    ti=np.where(ct<0,t0-a,2*half-t0-a)
    to=np.where(ct>0,b-t0,b+t0)
    rows=[]
    for label,key,arr in [('center',1,ti),('outer',2,to)]:
        q=arr[idx==g.n+key];rows.append(dict(destination=label,count=len(q),median=np.median(q),p95=np.quantile(q,.95),p99=np.quantile(q,.99),maximum=max(q)))
    rowsave('first_passage',rows)
if __name__=='__main__':history();mc_comparison();precursors()

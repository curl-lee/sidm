"""Deterministic angular integral for the missing free cone in the mixed number moment."""
import numpy as np
from scipy.special import roots_laguerre
from .phase_space import DATA,PI,F0,K,rule
from .analyze import grid_for,read,rowsave,root_between
def coefficients(gr,r):
    m=gr.m;y=m.psi(r);ang,wa=rule(5);xe,wx=rule(10);ee,ww=roots_laguerre(18)
    z,wz=rule(6);phi=2*PI*(np.arange(12)+.5)/12
    w=np.sqrt(2*(y+ee));cut=np.sqrt(np.maximum(0,1-2*m.inner*(1+m.inner*ee)/(r*w)**2))
    cw=cut[:,None]+(1-cut[:,None])*z;sw=np.sqrt(1-cw*cw)
    bath=4*PI*F0*ww[:,None]*w[:,None]*(1-cut[:,None])/2*wz
    res=[]
    for a,b in zip(gr.xe[:-1],gr.xe[1:]):
        dx=max(0,min(b,y)-a);x=a+dx*xe;s=np.sqrt(2*np.maximum(0,y-x))
        ll,hh=m.bounds(x);co=np.sqrt(np.maximum(0,1-(ll[:,None]+(hh-ll)[:,None]*gr.ue)/np.maximum(1e-80,(r*s[:,None])**2)))
        gap=-np.diff(co,axis=1);ct=co[:,1:,None]+gap[:,:,None]*ang
        shape=ct.shape;ct=ct.reshape(-1);st=np.sqrt(1-ct*ct)
        v=np.broadcast_to(s[:,None,None],shape).reshape(-1);xv=np.broadcast_to(x[:,None,None],shape).reshape(-1)
        transverse=st[:,None,None,None]*sw[None,:,:,None]*np.cos(phi)
        radial=ct[:,None,None,None]*cw[None,:,:,None];vw=2*v[:,None,None,None]*w[None,:,None,None]
        norm=v[:,None,None,None]**2+w[None,:,None,None]**2
        inv=.5*((norm+vw*(transverse+radial))**-.5+(norm+vw*(transverse-radial))**-.5)
        corr=(2*(xv[:,None,None]-ee[None,:,None])*inv.mean(3)*bath).sum((1,2)).reshape(shape)@wa
        val=4*PI*F0*dx*(wx*np.exp(x)*s)[:,None]*gap*corr
        res.append(val.sum(0))
    return np.concatenate(res)
def run():
    rows=[];rt=[]
    for tag in ['A_main','B_main','C_main','A_fine','B_fine','C_fine','C_seed']:
        name=tag.split('_')[0];output_name=name if tag.endswith('_main') else tag
        d=read(tag);g=grid_for(d);r=np.linspace(max(g.m.win_low, .35)+.001,.72,80)
        geom=np.array([g.at_r(v,30) for v in r]);base=2*K*(geom[:,3]-geom[:,0])
        net=base-np.array([coefficients(g,z) for z in r]) if name=='C' else base
        for i,t in enumerate(d['times'][1:],start=1):
            exact=net@d['hs'][i];iso=base@d['hs'][i]
            limits=(r.min()-.001,r.max()+.001);aa=root_between(r,exact,limits);bb=root_between(r,iso,limits)
            rows.append(dict(model=output_name,T=t,R_true=aa[-1] if aa else np.nan,R_meanE=bb[-1] if bb else np.nan,
                         roots=len(aa)))
            if i in (1,10,14,20,27):
                for z,q,q0 in zip(r,exact,iso):rt.append(dict(model=output_name,T=t,R=z,net_actual=q,net_if_full_bath=q0))
    rowsave('critical_radius',rows);rowsave('critical_profiles',rt)
if __name__=='__main__':run()

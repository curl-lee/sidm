"""First-hit flight and upper opacity for actual discarded daughters in the open model."""
import numpy as np
from .phase_space import PI,kepler_times
from .analyze import read,rowsave,grid_for
def run():
    d=read('C_main');gr=grid_for(d);rows=[]
    cap=max(1.,d['hs'].max())*np.exp(1/.35)*(np.sqrt(2/.35)+np.sqrt(8/PI))
    # Need branch sign for the current location. The four-tuples in selected contain
    # the directed hit flag for free daughters only. Generate velocity branches afresh.
    from scipy.stats import qmc
    from scipy.special import ndtri
    rng=qmc.Sobol(9,scramble=True,seed=418);samples={k:[] for k in ['center','outer']}
    for _ in range(32):
        u=rng.random(2**14);r=.35+1.65*u[:,0];a=ndtri(u[:,1:4]);b=ndtri(u[:,4:7])
        g=np.linalg.norm(a-b,axis=1);ct=2*u[:,7]-1;st=np.sqrt(1-ct*ct);ph=2*PI*u[:,8]
        off=.5*g[:,None]*np.stack((st*np.cos(ph),st*np.sin(ph),ct),1);v,w=(a+b)/2+off,(a+b)/2-off
        ia=gr.classify(r,a)[0];ib=gr.classify(r,b)[0];hh=np.r_[d['hs'][-1],1.,0.,0.,0.,0.]
        wt=r*r*1.65*np.exp(2/r)*g*hh[ia]*hh[ib]
        for vel in [v,w]:
            ids,x,ll=gr.classify(r,vel)
            for lab,code in [('center',1),('outer',2)]:
                ok=(ids==gr.n+code)&(wt>0);xx=x[ok];j=ll[ok];z=r[ok];inward=vel[ok,2]<0
                t=kepler_times(xx,j,z);tlo=kepler_times(xx,j,.35);thi=kepler_times(xx,j,2)
                width=thi-tlo;c=t-tlo;half=PI*(.5/xx)**1.5
                if lab=='center':
                    dt=np.where(inward,t-kepler_times(xx,j,.02),2*half-t-kepler_times(xx,j,.02))
                    dwell=np.where(inward,c,2*width-c)
                else:
                    dt=np.where(inward,kepler_times(xx,j,8)+t,kepler_times(xx,j,8)-t)
                    dwell=np.where(inward,width+c,width-c)
                samples[lab].append(np.array([dt,dwell,wt[ok]]))
    for lab,arr in samples.items():
        dt,wtime,wt=np.hstack(arr)
        for label,v in [('t_hit',dt),('t_in_window',wtime),('opacity_over_kappa_upper',wtime*cap)]:
            k=np.argsort(v);c=np.cumsum(wt[k]);med,p95,p99=np.interp([.5,.95,.99],c/c[-1],v[k])
            rows.append(dict(destination=lab,T=100,quantity=label,median=med,p95=p95,p99=p99,sample_max=max(v)))
    rowsave('actual_loss_flight_C',rows)
if __name__=='__main__':run()

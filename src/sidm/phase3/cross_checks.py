"""Independent open-bath source, energy flows, recent injection and orbital quadrature."""
import numpy as np
from scipy.stats import qmc
from scipy.integrate import quad
from .phase_space import DATA,PI,Grid,model,rule,F0
from .analyze import rowsave,read,grid_for
from .collision_operator import scattering_batches,selected
from .validation import vector,collide
def open_source():
    gr=Grid(model('C'),24,9);d=read('C_main');H=d['H'];samples=[]
    for rep in range(8):
        u=qmc.Sobol(9,scramble=True,seed=7112+rep).random_base2(17)
        r=.35+1.65*u[:,0];a=np.sqrt(2*(1/r-np.log1p(-u[:,1])));b=np.sqrt(2*(1/r-np.log1p(-u[:,2])))
        v=vector(u[:,3],u[:,4])*a[:,None];w=vector(u[:,5],u[:,6])*b[:,None]
        v1,v2,g=collide(v,w,vector(u[:,7],u[:,8]))
        usable=(gr.classify(r,v)[0]==gr.n)&(gr.classify(r,w)[0]==gr.n)
        weight=4*PI*r*r*1.65*.5*(4*PI*F0)**2*a*b*g*usable/len(r)
        count=np.zeros(gr.n+4)
        for vel in [v1,v2]:
            ids,x,j=gr.classify(r,vel);q=x>0
            count+=np.bincount(ids[q],weight[q],minlength=gr.n+4)
        samples.append(count)
    sa=np.array(samples);mean=sa.mean(0);sem=sa.std(0,ddof=1)/np.sqrt(len(sa))
    rowsave('open_source_cells',[dict(cell=i,independent=val,se=sem[i],operator=d['dN'][0,i]) for i,val in enumerate(mean[:gr.n])])
    rows=[]
    for label,idx,expected in [('all',slice(None),d['rates'][0,0,0]),('retained',slice(0,gr.n),d['dN'][0].sum()),
            ('center',gr.n+1,d['rates'][0,0,1]),('outer',gr.n+2,d['rates'][0,0,2])]:
        v=sa[:,idx];v=v.sum(1) if v.ndim==2 else v
        rows.append(dict(category=label,estimate=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),operator=expected))
    rowsave('open_source',rows)
def check_more():
    rows=[]
    for x,y in [(0.15,.7),(.55,1.1),(1,2),(1.6,2.2)]:
        a=quad(lambda z:quad(lambda q:1.,0,x-z)[0],0,x)[0]
        b=quad(lambda E2:quad(lambda U:np.sqrt(max(0,1-(E2+U)/(y-x))),0,y-x-E2)[0],0,y-x)[0]
        rows.append(dict(x=x,y=y,BB_reduced=a-2*b,analytic=x*x/2-8/15*(y-x)**2))
    rowsave('strong_BB',rows)
    rows=[]
    for name in 'ABCD':
        for k in [8,14,24]:
            gr=Grid(model(name,core=.7),10,4).orbit_measure(k)
            rows.append(dict(model=name,order=k,thermal_mass=gr.H.sum(),phase_volume=gr.phasevol.sum(),
                      max_residence_error=max(abs(gr.orad.sum(0)/gr.H-1))))
    rowsave('orbit_quadrature',rows)
def recent_population(t,gross,N,period,kap):
    window=kap*period
    out=[]
    for i,now in enumerate(t):
        if now==0:out.append(0.);continue
        start=np.maximum(0,now-window);integral=np.zeros_like(start)
        for j in range(i):
            a=np.clip((start-t[j])/(t[j+1]-t[j]),0,1)
            v0=gross[j]*(1-a)+gross[j+1]*a
            integral+=(t[j+1]-t[j])*(1-a)*(v0+gross[j+1])/2
        out.append(np.minimum(integral,N[i]).sum()/N[i].sum())
    return out
def flows():
    rows=[];recent=[]
    for name in 'ABC':
        d=read(name+'_main');gr=grid_for(d);N=d['hs']*d['H']
        for kap in [1e-6,.001,.01,.1]:
            frac=recent_population(d['times'],d['dN']+N*d['incidence'],N,d['period'],kap)
            for t,v in zip(d['times'][1:],frac[1:]):recent.append(dict(model=name,T=t,kappa=kap,recent_upper=v))
        if name!='C':continue
        # Same quadrature and normalization as the main run. Accumulate gross free energies
        # at births (through-flight propagation assumes negligible rescattering).
        for i in [0,14,20,27]:
            result=np.zeros((6,6))
            for batch in scattering_batches(gr,21,3041):
                r,ini,end,ww,ch,_=selected(gr,*batch)
                ii,ei,ji,fi=ini;oo,eo,jo,fo=end
                wt=ww*np.r_[d['hs'][i],1.][ii].prod(1)
                vals=[(ei<=0).sum(1),(eo<=0).sum(1),fo.sum(1),np.maximum(-ei,0).sum(1),
                      np.maximum(-eo,0).sum(1),(-eo*fo).sum(1)]
                for j,v in enumerate(vals):result[:,j]+=np.bincount(ch,wt*v,minlength=6)
            for ch,arr in zip(d['labels'],result):
                rows.append(dict(T=d['times'][i],channel=ch,NfreeIn=arr[0],NfreeOut=arr[1],NpositiveToCenter=arr[2],
                                NpositiveToOuter=arr[1]-arr[2],mechanicalIn=arr[3],mechanicalOut=arr[4],
                                mechanicalToCenter=arr[5],mechanicalToOuter=arr[4]-arr[5]))
    rowsave('free_flows_C',rows);rowsave('recent_phase',recent)
if __name__=='__main__':open_source();check_more();flows()

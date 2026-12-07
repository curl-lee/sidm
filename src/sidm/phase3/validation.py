"""Independent velocity/time integration. No imports from the preceding two stages."""
import json
import numpy as np
from scipy.stats import qmc
from scipy.special import roots_laguerre
from scipy.integrate import quad
from .phase_space import F0,Q0,K,PI,DATA,rule,kepler_times
def vector(u,v):
    c=2*u-1;s=np.sqrt(1-c*c);a=2*PI*v
    return np.column_stack([s*np.cos(a),s*np.sin(a),c])
def collide(a,b,n):
    c=(a+b)/2;g=np.linalg.norm(a-b,axis=1);off=g[:,None]*n/2
    return c+off,c-off,g
def audit():
    rows=[];cons=np.zeros(3)
    for rep in range(8):
        u=qmc.Sobol(8,scramble=True,seed=20261201+rep).random_base2(17);axis=vector(u[:,6],u[:,7])
        a=vector(u[:,0],u[:,1]);b=vector(u[:,2],u[:,3]);y=1.;c=np.sqrt(2*y)
        estimates={}
        for typ in ('uu','bu','bb'):
            if typ=='uu':
                va=np.sqrt(2*(y-np.log1p(-u[:,4])));vb=np.sqrt(2*(y-np.log1p(-u[:,5])))
                wt=.5*(4*PI*F0)**2*va*vb
            elif typ=='bu':
                va=np.full(len(u),np.sqrt(2*(y-.6)));vb=np.sqrt(2*(y-np.log1p(-u[:,5])))
                wt=4*PI*F0*vb
            else:va=c*np.cbrt(u[:,4]);vb=c*np.cbrt(u[:,5]);wt=np.full(len(u),.5)
            v=a*va[:,None];w=b*vb[:,None];one,two,g=collide(v,w,axis)
            e1=y-np.sum(one*one,1)/2;e2=y-np.sum(two*two,1)/2;n=(e1>0).astype(int)+(e2>0)
            cons=np.maximum(cons,[np.max(abs(v+w-one-two)),np.max(abs(va**2/2+vb**2/2-2*y+e1+e2)),
                         np.max(abs((v+w-one-two)[:,:2]))])
            wt=wt*g
            if typ=='uu':
                for i,(l,h) in enumerate([(0,.3),(.3,.7),(.7,1)]):
                    hit=((e1>l)&(e1<=h)).astype(int)+((e2>l)&(e2<=h))
                    volume=4*PI/3*((2*(y-l))**1.5-(2*(y-h))**1.5)
                    estimates['Q_bin'+str(i)]=(np.mean(wt*hit)/volume,Q0)
            elif typ=='bu':
                estimates.update(cap=(np.mean(wt*(n==2)),2*K*(.6-1+np.exp(-.6))),
                    eject=(np.mean(wt*(n==0)),2*K*np.exp(-.6)),total=(wt.mean(),K*(4+.8/3)),
                    net=(np.mean(wt*(n-1)),2*K*(-.4)))
            else:
                ev=(n==1)
                estimates.update(meanRel=(2*wt.mean()/c,36/35),bbEvents=(wt.mean()/c,18/35),
                                 evRate=(np.mean(wt*ev)/c,6/35),evProb=(np.sum(wt*ev)/wt.sum(),1/3),
                                 Uesc=(np.sum(wt*np.maximum(-np.minimum(e1,e2),0))/np.sum(wt*ev)/c**2,1/9))
        rows.append(estimates)
    summary={}
    for key in rows[0]:
        ar=np.array([r[key][0] for r in rows]);summary[key]=dict(estimate=ar.mean(),se=ar.std(ddof=1)/np.sqrt(len(ar)),exact=rows[0][key][1])
    # Independent integral in incident speed and scattering angle for 7 target/position pairs.
    uu,ww=roots_laguerre(100);vcos,weights=rule(96);cos=2*vcos-1;rr=[]
    for x,y in [(.2,.6),(.6,1),(.6,2),(1,1.2),(1,2.4),(1.8,2.4),(2.2,3)]:
        low,wl=rule(90);U=np.r_[x*low,x+uu];wu=np.r_[wl*x*np.exp(-x*low),ww*np.exp(-x)]
        v=np.sqrt(2*(y-x));w=np.sqrt(2*(y+U))[:,None]
        g=np.sqrt(v*v+w*w-2*v*w*cos);den=g*np.sqrt(v*v+w*w+2*v*w*cos)
        B=2*(x-U[:,None])/den;mw=4*PI*F0*w*g*wu[:,None]*weights
        val=np.array([(mw*np.maximum(B,0)).sum(),(mw*np.maximum(-B,0)).sum(),mw.sum()])
        ref=np.array([2*K*(x-1+np.exp(-x)),2*K*np.exp(-x),K*(2+2*y+v*v/3)])
        rr.append(dict(x=x,y=y,values=val.tolist(),exact=ref.tolist(),maxerr=max(abs(val-ref))))
    # Fixed end speed, reduced four-speed kernel. Check nonconstant input by another integration variable.
    lin=[]
    for x,y in [(.2,1.),(.7,1.),(1.,2.),(1.8,2.)]:
        weight=lambda z:min(1,np.sqrt((y-z)/(y-x)))
        freq=K*(2+2*y+2*(y-x)/3)
        obs=[4*K*quad(lambda z:weight(z)*z**p,0,y,points=[x])[0]-freq*x**p for p in (0,1)]
        exact=[2*K*(x-1),2*K*x*(x-1)+4*K*(-x*x/2+4*(y-x)**2/15)]
        lin.append(dict(x=x,y=y,obs=obs,exact=exact))
    # Residence and fixed-r phase density Jacobian evaluated via independent quadrature.
    a,e=.83,.73;p=a*(1-e);h=a*(1+e);x=.5/a;ll=a*(1-e*e)
    rad=lambda r:2/np.sqrt(2*(1/r-x)-ll/r**2)
    t=quad(rad,p,h,points=[p,h],epsabs=2e-9)[0]
    data=dict(forward=summary,quadrature=rr,strong=lin,max_conservation=cons.tolist(),
              period_integral=t,period_reference=2*PI*a**1.5)
    data['passed']=bool(max(abs(v['estimate']-v['exact'])/v['se'] for v in summary.values())<6
                     and max(row['maxerr'] for row in rr)<2e-5 and max(cons)<1e-12 and abs(t-2*PI*a**1.5)<1e-7)
    (DATA/'independent_audit.json').write_text(json.dumps(data,indent=2))
    if not data['passed']:raise AssertionError(data)
if __name__=='__main__':audit()

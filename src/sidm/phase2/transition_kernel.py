"""Forward gain kernels in (E',j') and inverse evaluation of L[F_src]."""
import numpy as np
from .common import (PI,TAU,F0,K,DATA,sample,direction,scatter,norm2,invariants,mean_se,
                    save_rows,rule,channels)
from .bu_scattering import rates
from .orbital_average import orbit_geometry,pair_geometry,duty

def analytic_bu(a,e,window):
    low,high=window
    if e==0:
        active=float(low<=a<=high)
        cap,_,ej,total,net=rates(.5/a,1/a)
        return active*np.array([total,cap,ej,net])
    def anomaly(b):
        if b<=a*(1-e):return 0.
        if b>=a*(1+e):return PI
        return np.arccos((1-b/a)/e)
    l,h=anomaly(low),anomaly(high)
    width=h-l
    F=(width-e*(np.sin(h)-np.sin(l)))/PI
    x=.5/a
    total=K*((2-2*x/3)*F+8*width/(3*a*PI))
    cap,_,ej,*_=rates(x,x)
    return np.array([total,F*cap,F*ej,F*(cap-ej)])

def bb_pair_integral(a1,e1,a2,e2,n,window=(0.,np.inf)):
    theta,wd=rule(0,PI/2,n); phi,wp=rule(0,TAU,n)
    r,vr1,vr2,geom=pair_geometry(a1,e1,a2,e2,theta,window)
    t1=np.sqrt(a1*(1-e1**2))/r;t2=np.sqrt(a2*(1-e2**2))/r
    total=evap=0.
    for sign in (-1,1):
        dot=t1[:,None]*t2[:,None]*np.cos(phi)+sign*(vr1*vr2)[:,None]
        sumsq=(t1*t1+t2*t2+vr1*vr1+vr2*vr2)[:,None]
        rel=np.sqrt(sumsq-2*dot)
        d=.25*rel*np.sqrt(sumsq+2*dot)
        m=.25/a1+.25/a2
        W=(geom*wd)[:,None]*wp/TAU/2
        total+=np.sum(W*rel)
        evap+=np.sum(W*rel*np.maximum(0,1-m/d))
    return np.array([total,0.,evap,-evap])

def one_kernel(tag,par,window,pair=False):
    a,e=par[:2]; x=.5/a
    if pair:
        a2,e2=par[2:]
        if e==0 or e2==0:
            raise ValueError('Use finite parent bins or a circular delta measure for bb kernels')
        low=max(a*(1-e),a2*(1-e2),window[0]);hi=min(a*(1+e),a2*(1+e2),window[1])
        if hi>low and ((low==a*(1-e)==a2*(1-e2)) or (hi==a*(1+e)==a2*(1+e2))):
            raise ValueError('A shared cold turning point requires a finite parent bin')
        expected=bb_pair_integral(*par,192,window) if hi>low else np.zeros(4)
    else:
        low=max(a*(1-e),window[0]);hi=min(a*(1+e),window[1])
        expected=analytic_bu(a,e,window)
    empty=hi<=low and not (e==0 and not pair and window[0]<=a<=window[1])
    xe=np.linspace(0,1/(a*(1-e) if empty else low),49)
    je=np.linspace(0,np.sqrt(2*(a*(1+e) if empty else hi)),45)
    hist=[]; groups={}; crossings=[]; conservation=0.
    for rep in range(10):
        u=sample(240+(1 if pair else 0),rep,17,7)
        if empty:
            hist.append(np.zeros((len(xe)-1,len(je)-1)))
            crossings.append(np.zeros(5))
            for p in (13,15,17):groups.setdefault(p,[]).append(np.zeros(4))
            continue
        if not pair:
            r,v,phasewt=orbit_geometry(a,e,TAU*u[:,0])
            z=-np.log1p(-u[:,1]);wmag=np.sqrt(2*(1/r+z))
            w=wmag[:,None]*direction(2*u[:,2]-1,TAU*u[:,3])
            weight=phasewt*4*PI*F0*wmag*((r>=window[0])&(r<=window[1]))
        else:
            r,vr1,vr2,geom=pair_geometry(*par,(PI/2)*u[:,0],window)
            v=np.column_stack([np.sqrt(a*(1-e*e))/r,np.zeros_like(r),np.where(u[:,1]>.5,vr1,-vr1)])
            phase=TAU*u[:,2];vt2=np.sqrt(a2*(1-e2*e2))/r
            w=np.column_stack([vt2*np.cos(phase),vt2*np.sin(phase),np.where(u[:,3]>.5,vr2,-vr2)])
            weight=geom*(PI/2)
        one,two,g=scatter(v,w,direction(2*u[:,4]-1,TAU*u[:,5]))
        weight*=g
        e1,j1=invariants(one,r);e2f,j2=invariants(two,r)
        n=(e1>0).astype(int)+(e2f>0)
        deep=(e1>1).astype(int)+(e2f>1)
        crossings.append(np.array([np.sum(weight*val) for val in
                         (deep>0,deep==2,deep,n-deep,(n-deep)>0)])/weight.sum())
        number_initial=2 if pair else 1
        vals=np.column_stack([weight,weight*((n==2) if not pair else np.zeros_like(n)),
                              weight*(n==(1 if pair else 0)),weight*(n-number_initial)])
        for p in (13,15,17):
            groups.setdefault(p,[]).append(vals[:2**p].mean(0))
        hit=np.zeros((len(xe)-1,len(je)-1))
        for eb,jb in ((e1,j1),(e2f,j2)):
            accept=(eb>0)&(weight>0)
            hit+=np.histogram2d(eb[accept],jb[accept],bins=(xe,je),weights=weight[accept])[0]/len(u)
        conservation=max(conservation,abs(hit.sum()-np.mean(weight*n)))
        hist.append(hit)
    mean,se=mean_se(hist)
    np.savez_compressed(DATA/(tag+'.npz'),energy_edges=xe,j_edges=je,
                        bin_integrals=mean,bin_se=se,parent=par,window=window)
    rows=[]
    for p,vals in groups.items():
        m,se=mean_se(vals)
        for i,quantity in enumerate(('events','new_capture','escape','net')):
            rows.append(dict(kernel=tag,level=p,quantity=quantity,estimate=m[i],se=se[i],
                        reference=expected[i],sum_hist_max_abs=conservation))
    crossing_mean,crossing_se=mean_se(crossings)
    crossing_rows=[dict(kernel=tag,quantity=q,per_event=v,se=err) for q,v,err in
          zip(('at_least_one_deep','two_deep','deep_yield','weak_yield','at_least_one_weak'),crossing_mean,crossing_se)]
    if empty:
        for row in crossing_rows:row.update(per_event='',se='')
    return rows,crossing_rows

def inverse_window():
    """True inverse mixed-collision gain, applied to the phase-averaged shell source.

    Two disjoint companion energy proposals cover [0,infinity). Work with a local
    clamped background and a common spatial window on all channels.
    """
    rows=[];inner,outer=.35,2.
    for x in (.18,.3,.5,.75,1.,1.4,1.85,2.4):
        a=.5/x
        for e in (.20,.75):
            incoming_duty=duty(x,np.sqrt(a*(1-e*e)),inner,outer)
            finite_total=analytic_bu(a,e,(inner,outer))[0]
            batches=[]
            for rep in range(10):
                u=sample(288,rep,15,6)
                r,v,phase=orbit_geometry(a,e,TAU*u[:,0])
                y=1/r
                wdir=direction(2*u[:,2]-1,TAU*u[:,3])
                axis=direction(2*u[:,4]-1,TAU*u[:,5])
                finite=np.zeros(len(r));unlimited=np.zeros(len(r))
                for tail in (False,True):
                    if tail:
                        excess=-np.log1p(-u[:,1]); k2=y+x+excess; jac=np.exp(excess)
                    else:
                        k2=(y+x)*u[:,1];jac=y+x
                    speed=np.sqrt(2*k2)
                    one,two,g=scatter(v,speed[:,None]*wdir,axis)
                    ea,ja=invariants(one,r);eb,jb=invariants(two,r)
                    incoming=np.maximum(ea,eb);free=np.minimum(ea,eb)
                    mixed=(incoming>0)&(free<0)
                    j=np.where(ea>eb,ja,jb)
                    val=phase[mixed]*4*PI*speed[mixed]*jac[mixed]*g[mixed]*F0*np.exp(free[mixed])
                    unlimited[mixed]+=val
                    finite[mixed]+=val*((r[mixed]>=inner)&(r[mixed]<=outer))*duty(
                        incoming[mixed],j[mixed],inner,outer)
                batches.append((finite.mean()-finite_total*incoming_duty,
                            unlimited.mean()-analytic_bu(a,e,(0.,np.inf))[0]))
            m,se=mean_se(batches)
            rows.append(dict(x=x,e=e,F=incoming_duty,finite_L=m[0],finite_se=se[0],
                             uniform_L=m[1],uniform_se=se[1],uniform_exact=2*K*(x-1)))
    save_rows('window_correction',rows)

def run():
    rows=[];crossings=[]
    for tag,par,W,pair in [('kernel_bu_weak',(.95,.55),(0.,np.inf),False),
        ('kernel_bu_critical',(.5,.65),(0.,np.inf),False),
        ('kernel_bu_deep',(1/3,.55),(0.,np.inf),False),
        ('kernel_bu_window',(.95,.55),(.6,1.2),False),
        ('kernel_bb',(.85,.65,1.35,.48),(0.,np.inf),True),
        ('kernel_bb_window',(.85,.65,1.35,.48),(.9,1.1),True)]:
        group,deep=one_kernel(tag,par,W,pair)
        rows.extend(group);crossings.extend(deep)
    save_rows('kernel_crossings',crossings)
    save_rows('kernel_moments',rows)
    inverse_window()
if __name__=='__main__':run()

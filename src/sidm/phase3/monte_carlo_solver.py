"""Unbinned weighted particles, independent forward scattering and shell DSMC."""
import numpy as np
from .phase_space import PI,K,Q0,DATA
from scipy.stats import qmc
def iso(n,rng):
    c=rng.uniform(-1,1,n);a=rng.uniform(0,2*PI,n);s=np.sqrt(1-c*c)
    return np.column_stack((s*np.cos(a),s*np.sin(a),c))
def post(v,w,rng):
    center=(v+w)/2;off=np.linalg.norm(v-w,axis=1)[:,None]*iso(len(v),rng)/2
    return center+off,center-off
def inv(r,v):return 1/r-(v*v).sum(1)/2,r*r*(v[:,:2]**2).sum(1)
def orbit_intervals(x,j2,win,reflect):
    a=.5/x;e=np.sqrt(np.maximum(0,1-j2/a));p=j2/(1+e);h=2*a-p
    def angle(R):return 2*np.arctan2(np.sqrt(np.maximum(0,R-p)),np.sqrt(np.maximum(0,h-R)))
    l,u=angle(win[0]),angle(win[1])
    M=lambda b:b-e*np.sin(b)
    width=M(u)-M(l);den=width if reflect else np.pi*np.ones_like(x)
    return a,e,l,u,den
def phase(a,e,l,u,c0,c1,rng):
    """Invert c0*u-c1*e*sin(u) on the given anomaly interval."""
    primitive=lambda z:c0*z-c1*e*np.sin(z)
    target=primitive(l)+rng.random(len(a))*(primitive(u)-primitive(l))
    low=l.copy();high=u.copy()
    for _ in range(24):
        mid=(low+high)/2;mask=primitive(mid)<target
        low=np.where(mask,mid,low);high=np.where(mask,high,mid)
    theta=(low+high)/2;r=a*(1-e*np.cos(theta))
    vr=np.sqrt(a)*e*np.sin(theta)/r*rng.choice([-1.,1.],len(r))
    vt=np.sqrt(a*(1-e*e))/r;ang=rng.uniform(0,2*PI,len(a))
    return r,np.column_stack([vt*np.cos(ang),vt*np.sin(ang),vr])
def background(v,r,rng):
    speed=np.linalg.norm(v,axis=1);y=1/r
    # The U-marginal is a mixture of exponential and Gamma(2) laws.
    U=rng.exponential(size=len(r))+rng.exponential(size=len(r))*(rng.random(len(r))<2/(2+2*y+speed**2/3))
    w=np.sqrt(2*(y+U))
    angular_draw=rng.random(len(r))
    g=np.cbrt((w+speed)**3-angular_draw*((w+speed)**3-(w-speed)**3))
    c=np.clip(np.divide(w*w+speed**2-g*g,2*w*speed,out=2*angular_draw-1,where=speed>0),-1,1)
    ev=np.divide(v,speed[:,None],out=np.zeros_like(v),where=speed[:,None]>0)
    ev[speed==0,2]=1
    basis=np.zeros_like(v)
    basis[np.arange(len(v)),np.argmin(abs(ev),axis=1)]=1
    t1=np.cross(ev,basis);t1/=np.linalg.norm(t1,axis=1)[:,None];t2=np.cross(ev,t1)
    phi=rng.uniform(0,2*PI,len(r));t=t1*np.cos(phi)[:,None]+t2*np.sin(phi)[:,None]
    return w[:,None]*(c[:,None]*ev+np.sqrt(1-c*c)[:,None]*t)
def simulation(name,Tout,dt,wp,shells,seed):
    rng=np.random.default_rng(seed);reflect=name=='A';win=(.5,4.) if reflect else (.35,2.)
    xmin=0 if reflect else .004
    edges=np.geomspace(*win,shells+1);vol=4*PI/3*np.diff(edges**3)
    rate=32*PI**2/9*Q0*2**1.5*(win[1]**1.5-win[0]**1.5)
    x=np.array([]);j=np.array([]);out=[];t=0.;pmax=0.
    def newborn(delta):
        n=rng.poisson(rate*delta/wp)
        r=(win[0]**1.5+rng.random(n)*(win[1]**1.5-win[0]**1.5))**(2/3)
        v=iso(n,rng)*(np.sqrt(2/r)*np.cbrt(rng.random(n)))[:,None]
        xx,jj=inv(r,v);ok=xx>xmin
        return xx[ok],jj[ok]
    for stop in Tout:
        while t<stop-2e-13:
            d=min(dt,stop-t)
            xx,jj=newborn(d/2);x=np.r_[x,xx];j=np.r_[j,jj]
            a,e,l,u,den=orbit_intervals(x,j,win,reflect)
            dw=u-l;dm=dw-e*(np.sin(u)-np.sin(l))
            aa=2-2*x/3;bb=8/(3*a);freq=K*(aa*dm+bb*dw)/den
            # Independent exponential clock per bound tracer; at most one mixed update in this substep.
            event=(rng.exponential(size=len(x))<freq*d)
            if event.any():
                q=event;r,v=phase(a[q],e[q],l[q],u[q],aa[q]+bb[q],aa[q],rng)
                v1,v2=post(v,background(v,r,rng),rng)
                ea,ja=inv(r,v1);eb,jb=inv(r,v2)
                keepa=ea>xmin;keepb=eb>xmin
                x=np.r_[x[~q],ea[keepa],eb[keepb]];j=np.r_[j[~q],ja[keepa],jb[keepb]]
            a,e,l,u,den=orbit_intervals(x,j,win,reflect)
            dm=(u-l)-e*(np.sin(u)-np.sin(l))
            active=np.flatnonzero(rng.random(len(x))<dm/den)
            if len(active)>1:
                r,v=phase(a[active],e[active],l[active],u[active],1.,1.,rng)
                sh=np.clip(np.searchsorted(edges,r)-1,0,shells-1)
                perm=np.lexsort((rng.random(len(active)),sh));pop=np.bincount(sh,minlength=shells)
                starts=np.cumsum(pop)-pop;offset=np.arange(len(perm))-starts[sh[perm]]
                i=perm[(offset%2==0)&(offset+1<pop[sh[perm]])]
                k=perm[np.flatnonzero((offset%2==0)&(offset+1<pop[sh[perm]]))+1]
                nh=pop[sh[i]]
                g=np.linalg.norm(v[i]-v[k],axis=1);chance=wp*g*d/vol[sh[i]]*(nh-(nh%2==0))
                if len(chance):pmax=max(pmax,chance.max())
                if np.any(chance>1):raise ValueError('reduce DSMC time step')
                q=rng.random(len(i))<chance;i,k=i[q],k[q]
                if len(i):
                    rc=2*r[i]*r[k]/(r[i]+r[k]);v1,v2=post(v[i],v[k],rng)
                    x[active[i]],j[active[i]]=inv(rc,v1);x[active[k]],j[active[k]]=inv(rc,v2)
                    ok=x>xmin;x=x[ok];j=j[ok]
            xx,jj=newborn(d/2);x=np.r_[x,xx];j=np.r_[j,jj];t+=d
        # Spatial mass inside r=1, from the exact time fraction of unbinned orbits.
        aa,ee,ll,uu,de=orbit_intervals(x,j,win,reflect)
        p=j/(1+ee);h=2*aa-p
        u1=2*np.arctan2(np.sqrt(np.maximum(0,1-p)),np.sqrt(np.maximum(0,h-1)))
        m1=u1-ee*np.sin(u1); frac=(m1-(ll-ee*np.sin(ll)))/de if reflect else m1/PI
        out.append([len(x)*wp,x.sum()*wp,(x>1).sum()*wp,j.sum()*wp,wp*np.clip(frac,0,1).sum()])
    return np.asarray(out),pmax
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('name');a=ap.parse_args()
    times=np.array([.1,.3,1.,3.,6.])
    for tag,dt,wp,shell in [('base',.0125,.025,18),('fine',.00625,.0125,28)]:
        rows=[];pmax=0.
        for rep in range(8):
            y,q=simulation(a.name,times,dt,wp,shell,2026+119*rep+(2341 if tag=='fine' else 0))
            rows.append(y);pmax=max(pmax,q)
        np.savez_compressed(DATA/f'particles_{a.name}_{tag}.npz',times=times,samples=rows,
                            mean=np.mean(rows,0),se=np.std(rows,0,ddof=1)/np.sqrt(len(rows)),
                            max_probability=pmax,dt=dt,particle_weight=wp,shells=shell)
        print(a.name,tag,np.mean(rows,0)[-1],pmax,flush=True)

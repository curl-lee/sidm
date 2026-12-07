"""Start with two unbound particles and an independently drawn outgoing axis.

No capture probability, uniform bound-velocity assumption, or target radial
law enters the collision weights. Length, mu, sigma, n_infty, and s are unity.
"""
import numpy as np
from scipy.stats import qmc
from .experiments import emit

PI=np.pi
R,L=.02,1.
F0=(2*PI)**(-1.5)
LEVELS=(13,15,17)
REPS=12
EDGES=np.array([0,.06,.15,.35,.61,1.,1.55,2.5,5.,12.,np.inf])

def sample(rep,power,dim,stream):
    seed=int(np.random.SeedSequence([394101,stream,rep]).generate_state(1)[0])
    return qmc.Sobol(d=dim,scramble=True,seed=seed).random_base2(power)

def direction(c,phi):
    lateral=np.sqrt((1-c)*(1+c))
    return np.column_stack((lateral*np.cos(phi),lateral*np.sin(phi),c))

def collision_draw(r,u):
    h=2/r
    w1=np.sqrt(h-2*np.log1p(-u[:,0]))
    w2=np.sqrt(h-2*np.log1p(-u[:,1]))
    first=w1[:,None]*direction(2*u[:,2]-1,np.zeros(len(u)))
    second=w2[:,None]*direction(2*u[:,3]-1,2*PI*u[:,4])
    center=.5*(first+second)
    rel=np.linalg.norm(first-second,axis=1)
    outgoing=.5*rel[:,None]*direction(2*u[:,5]-1,2*PI*u[:,6])
    one,two=center+outgoing,center-outgoing
    v1sq=np.einsum('ij,ij->i',one,one)
    v2sq=np.einsum('ij,ij->i',two,two)
    assert not np.any((v1sq<h)&(v2sq<h))
    slower=np.where((v1sq<v2sq)[:,None],one,two)
    return slower,np.minimum(v1sq,v2sq),.5*(4*PI*F0)**2*w1*w2*rel

def kepler_radius(M,a,p):
    """Independent bisection of Kepler's equation; series evaluation near zero."""
    # Fold with fmod(abs) first; wrapping tiny positive M about +/-pi would lose precision.
    rem=np.fmod(np.abs(M),2*PI)
    target=np.minimum(rem,2*PI-rem)
    lo=np.zeros_like(target);hi=np.full_like(target,PI)
    e=1-p/a
    for _ in range(52):
        mid=.5*(lo+hi)
        small=(p/a)*mid+e*mid**3*(1/6-mid**2/120+mid**4/5040-mid**6/362880)
        mean=np.where(mid<.035,small,mid-e*np.sin(mid))
        before=mean<target
        lo=np.where(before,mid,lo)
        hi=np.where(before,hi,mid)
    return p+2*(a-p)*np.sin(.25*(lo+hi))**2

def summarize(values):
    return np.mean(values,axis=0),np.std(values,axis=0,ddof=1)/np.sqrt(len(values))

def global_events():
    buckets={}
    for rep in range(REPS):
        u=sample(rep,17,10,10)
        r=R+(L-R)*u[:,0]
        vel,vsq,weight=collision_draw(r,u[:,1:8])
        accepted=np.flatnonzero(vsq<2/r)
        b=r[accepted];v=vel[accepted]
        weight=weight[accepted]*4*PI*(L-R)*b*b
        binding=1/b-vsq[accepted]/2
        a=.5/binding
        j2=b*b*(v[:,0]**2+v[:,1]**2)
        ec=1-b/a;es=b*v[:,2]/np.sqrt(a)
        ecc=np.hypot(ec,es);p=j2/(1+ecc)
        psi=np.arctan2(es,ec)
        M0=(p/a)*psi+ecc*np.where(abs(psi)<.035,psi**3*(1/6-psi**2/120+psi**4/5040-psi**6/362880),psi-np.sin(psi))
        draws={'mean':kepler_radius(2*PI*u[accepted,8],a,p)}
        for age in (.1,1.,10.,100.):
            advance=2*PI*age/a**1.5
            draws[f'cohort_{age:g}']=kepler_radius(M0+advance,a,p)
            draws[f'acc_{age:g}']=kepler_radius(M0+advance*u[accepted,9],a,p)
        for h in (np.inf,2.):
            mask=(2*a-p)<=h
            for key,radii in draws.items():
                for level in LEVELS:
                    count=mask&(accepted<2**level)
                    hist=np.histogram(radii[count],bins=EDGES,weights=weight[count])[0]/2**level
                    buckets.setdefault((key,h,level),[]).append(hist)
    rows=[]
    for (kind,h,n),val in buckets.items():
        point,err=summarize(val)
        total,te=summarize(np.sum(val,axis=1))
        for i,(lo,hi) in enumerate(zip(EDGES,EDGES[1:])):
            rows.append(dict(kind=kind,H=h,level=n,lo=lo,hi=hi,number_rate=point[i],se=err[i],
                              all_rate=total,all_se=te))
    emit('raw_orbits',rows)

def local_events():
    rows=[]
    for ix,esc in enumerate((.4,1.,3.,8.)):
        r=2/esc**2
        groups={}
        for rep in range(REPS):
            u=sample(rep,17,7,60+ix)
            v,vsq,weight=collision_draw(np.full(len(u),r),u)
            speed=np.sqrt(vsq)
            c=v[:,2]/speed
            for b0,b1 in ((0,.5),(.5,.8),(.8,1.),(0,1.)):
                for c0,c1 in ((-1.,1.),(-1.,-.3),(-.3,.4),(.4,1.)):
                    z=weight*((speed>=b0*esc)&(speed<b1*esc)&(c>=c0)&(c<c1))
                    for level in LEVELS:
                        groups.setdefault((b0,b1,c0,c1,level),[]).append(z[:2**level].mean())
        for (b0,b1,c0,c1,n),arr in groups.items():
            mean,se=summarize(arr)
            exact=4/(3*PI)*esc**3*(b1**3-b0**3)*(c1-c0)/2
            rows.append(dict(vesc=esc,b0=b0,b1=b1,c0=c0,c1=c1,level=n,rate=mean,se=se,expected=exact))
    emit('raw_local',rows)

if __name__=='__main__':
    local_events()
    global_events()

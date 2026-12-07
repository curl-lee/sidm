"""Exact local sampling and explicit isotropic COM scattering (s=1).
Pairs are sampled from f/n, then weighted by relative speed, never unweighted.
"""
import numpy as np

def directions(rng,n):
    z=rng.uniform(-1,1,n); phi=rng.uniform(0,2*np.pi,n)
    q=np.sqrt(1-z*z)
    return np.column_stack((q*np.cos(phi),q*np.sin(phi),z))

def local_velocities(rng,n,a):
    # t=(w^2-a^2)/2, target proportional sqrt(a^2+2t)*exp(-t).
    # Envelope (a+sqrt(2t))*exp(-t): exponential/Gamma(3/2) mixture.
    vals=[]; size=0
    while size<n:
        m=int((n-size)*1.4)+20
        use_exp=rng.random(m)<a/(a+np.sqrt(np.pi/2))
        t=rng.gamma(1.5,1,m)
        t[use_exp]=rng.exponential(1,use_exp.sum())
        accept=rng.random(m)<np.sqrt(a*a+2*t)/(a+np.sqrt(2*t))
        v=np.sqrt(a*a+2*t[accept]); vals.append(v); size+=len(v)
    return np.concatenate(vals)[:n,None]*directions(rng,n)

def collision_batch(rng,n,a):
    v1=local_velocities(rng,n,a); v2=local_velocities(rng,n,a)
    V=(v1+v2)/2; q=(v1-v2)/2
    qabs=np.linalg.norm(q,axis=1)
    u=qabs[:,None]*directions(rng,n)
    o1=V+u; o2=V-u
    e1=np.sum(o1*o1,axis=1); e2=np.sum(o2*o2,axis=1)
    c1=e1<a*a; c2=e2<a*a
    if np.any(c1&c2): raise AssertionError('double capture is impossible')
    cap=c1|c2
    vel=np.where(c1[:,None],o1,o2)[cap]
    rel=2*qabs
    x=np.sum(vel*vel,axis=1)/a**2-1
    # Fixed radial axis z; spherical symmetry permits this choice.
    y=np.linalg.norm(vel[:,:2],axis=1)/a
    energy_err=np.max(np.abs(e1+e2-np.sum(v1*v1+v2*v2,axis=1))/(1+e1+e2))
    momentum_err=np.max(np.abs(o1+o2-v1-v2))/(1+np.max(np.abs(v1)+np.abs(v2)))
    return dict(x=x,y=y,weight=rel[cap],mean_weighted_capture=np.mean(rel*cap),
                mean_rel=np.mean(rel),pair_capture_fraction=np.mean(cap),
                energy_err=energy_err,momentum_err=momentum_err)

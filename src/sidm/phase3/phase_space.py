"""Finite orbit cells, clipped periods and two independent phase-space projections."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre, erfcx
from scipy.optimize import brentq
from pathlib import Path
import json

from sidm.paths import run_root
ROOT = run_root("phase3")
DATA=ROOT/'data'
FIG=ROOT/'figures'
from sidm.background import bath_density_ratio
from sidm.constants import PI, F0, Q0, K
@lru_cache(None)
def rule(n):
    x,w=roots_legendre(n)
    return (x+1)/2,w/2
def bath(y):
    return bath_density_ratio(y)
@dataclass(frozen=True)
class Model:
    name:str
    inner:float
    outer:float
    win_low:float
    win_high:float
    core:float=0.
    xmin:float=0.
    losscone:bool=True
    def psi(self,r):return 1/np.hypot(r,self.core)
    def circular_radius(self,x):
        if self.core==0:return .5/x
        b=self.core
        pc=2/(np.sqrt(3)*b)*np.sinh(np.arcsinh(3*np.sqrt(3)*b*x)/3)
        return np.sqrt(np.maximum(0,pc**-2-b*b))
    def bounds(self,x):
        xm=np.maximum(x,1e-100)
        rc=np.clip(self.circular_radius(xm),self.win_low,self.win_high)
        high=2*rc**2*(self.psi(rc)-x)
        if self.name=='C':
            low=np.maximum(0,np.maximum(2*self.inner*(1-self.inner*x),2*self.outer*(1-self.outer*x)))
        else:low=np.zeros_like(high)
        return low,np.maximum(high,low)
    def xlimits(self):
        if self.name=='C':return 1/(self.outer+self.win_high),1/(self.inner+self.win_low)
        return self.xmin,self.psi(self.win_low)
def model(name,xmin=.004,core=.5,inner=.5,losscone=True):
    if name=='A':return Model(name,inner,4.,inner,4.)
    if name=='B':return Model(name,0.,np.inf,.35,2.,xmin=xmin)
    if name=='C':return Model(name,.02,8.,.35,2.,losscone=losscone)
    if name=='D':return Model(name,0.,4.,0.,4.,core)
    raise ValueError(name)

def anomaly(r,a,p,h):
    return 2*np.arctan2(np.sqrt(np.maximum(r-p,0)),np.sqrt(np.maximum(h-r,0)))
def mean_anomaly(u,e,por):
    diff=np.where(abs(u)<.08,u**3*(1/6-u*u/120+u**4/5040-u**6/362880),u-np.sin(u))
    return por*u+e*diff
def kepler_times(x,l2,r):
    """Outward time from periapsis, extended as constants outside radial support."""
    a=.5/x;e=np.sqrt(np.maximum(0,1-l2/a));p=l2/(1+e);h=a*(1+e)
    u=anomaly(r,a,p,h)
    t=a**1.5*mean_anomaly(u,e,p/a)
    # The radial measure of an exactly circular orbit is a point mass.
    return np.where(e==0,PI*a**1.5*(r>=a),t)
def kepler_dwell(x,l2,left,right,edges='open'):
    """Time in a radial interval per radial cycle; shell bins use (left,right]."""
    a=.5/x
    base=2*(kepler_times(x,l2,right)-kepler_times(x,l2,left))
    if edges=='open':inside=(a>left)&(a<right)
    elif edges=='closed':inside=(a>=left)&(a<=right)
    elif edges=='shell':inside=(a>left)&(a<=right)
    else:raise ValueError(edges)
    return np.where(l2>=a,2*PI*a**1.5*inside,base)
def plummer_turn(x,l2,m):
    rc=m.circular_radius(x)
    f=lambda r:2*r*r*(m.psi(r)-x)-l2
    p=0. if l2==0 else brentq(f,0,rc,xtol=2e-14)
    h=brentq(f,rc,1/x+rc,xtol=2e-14)
    return p,h
def plummer_time(x,l2,m,p,h,top):
    end=min(top,h)
    if end<=p:return 0.
    t,w=rule(24);theta=t*PI/2
    rr=p+(end-p)*np.sin(theta)**2
    return np.sum(w*PI*(end-p)*np.sin(theta)*np.cos(theta)/
                  np.sqrt(2*(m.psi(rr)-x)-l2/rr**2))
def xedges(m,ne):
    lo,hi=m.xlimits()
    left=ne//2;right=ne-left
    if m.name=='B': l=np.geomspace(lo,1,left+1)
    else:l=np.linspace(lo,1,left+1)
    return np.r_[l,np.linspace(1,hi,right+1)[1:]]
def radial_edges(m):
    if m.name=='A':return np.geomspace(m.inner,m.outer,35)
    if m.name=='B':return np.r_[0,np.geomspace(.02,1/m.xmin,74)]
    if m.name=='C':return np.geomspace(m.inner,m.outer,51)
    return np.r_[0,np.geomspace(.025,4,46)]
class Grid:
    def __init__(self,m,ne,nj):
        self.m=m;self.ne=ne;self.nj=nj;self.n=ne*nj
        self.xe=xedges(m,ne);self.ue=np.linspace(0,1,nj+1)
        self.re=radial_edges(m);self.radius=((self.re[1:]**3+self.re[:-1]**3)/2)**(1/3)
    def classify(self,r,v):
        """Codes n=free, n+1..3=negative-energy center/outer/numeric, n+4=empty free cone."""
        x=self.m.psi(r)-np.sum(v*v,axis=1)/2
        l2=r*r*np.sum(v[:,:2]**2,axis=1)
        return self.classify_invariants(x,l2,v[:,2]),x,l2
    def classify_invariants(self,x,l2,vr):
        m=self.m;ids=np.full(x.shape,self.n,dtype=np.int32);bound=x>0
        if m.name=='C':
            hitin=l2<2*m.inner*(1-m.inner*x);hitout=l2<2*m.outer*(1-m.outer*x)
            inner=hitin&((vr<0)|~hitout)
            ids[bound&inner]=self.n+1;ids[bound&hitout&~inner]=self.n+2
            if m.losscone:ids[~bound&hitin&(vr>0)]=self.n+4
        live=bound&(ids==self.n)
        cut=live&(x<self.xe[0]);ids[cut]=self.n+3;live&=~cut
        if np.any(live):
            xx=x[live];lo,hi=m.bounds(xx)
            if np.any(hi<=lo):raise ValueError('state cannot occupy the collision window')
            u=(l2[live]-lo)/(hi-lo)
            ie=np.searchsorted(self.xe,xx,side='right')-1
            ids[live]=np.minimum(ie,self.ne-1)*self.nj+np.clip((u*self.nj).astype(int),0,self.nj-1)
        return ids
    def orbit_measure(self,order=10):
        m=self.m;t,w=rule(order);u,wu=rule(max(6,order//2))
        X=self.xe[:-1,None]+np.diff(self.xe)[:,None]*t
        lo,hi=m.bounds(X);iq=np.arange(self.nj)
        l2=lo[:,None,:,None]+(hi-lo)[:,None,:,None]*(iq[None,:,None,None]+u)/self.nj
        x=np.broadcast_to(X[:,None,:,None],l2.shape);r0=m.inner
        jac=4*PI**2*((hi-lo)*np.diff(self.xe)[:,None]*w)[:,None,:,None]*wu/self.nj
        if m.core==0:
            kepl=2*PI*(.5/x)**1.5
            if m.name=='A':
                t0=kepler_times(x,l2,r0)
                period=2*(kepler_times(x,l2,m.outer)-t0)
            else:t0=np.zeros_like(x);period=kepl
            mass_shell=[]
            for rl,rh in zip(self.re[:-1],self.re[1:]):
                mass_shell.append(2*(kepler_times(x,l2,rh)-kepler_times(x,l2,rl)))
            shell=np.asarray(mass_shell)
        else:
            # Plummer orbits are integrated in the actual potential with the outer wall.
            shell=np.zeros((len(self.re)-1,)+x.shape)
            flat=shell.reshape((len(self.re)-1,-1))
            for i,(xx,ll) in enumerate(zip(x.flat,l2.flat)):
                p,h=plummer_turn(xx,ll,m)
                times=[plummer_time(xx,ll,m,p,h,r) for r in self.re]
                flat[:,i]=2*np.diff(times)
            period=shell.sum(0)
        def summed(a):return a.sum(axis=(-2,-1)).reshape(-1)
        wt=jac*F0*np.exp(x);H=summed(wt*period)
        if np.any(H<=0):raise ValueError('empty orbit cell')
        self.H=H;self.phasevol=summed(jac*period)
        win=period if m.name in ("A","D") else kepler_dwell(x,l2,m.win_low,m.win_high)
        self.source=Q0*summed(jac*win)
        self.meanE=summed(wt*period*x)/H
        self.period=summed(wt*period**2)/H
        self.orad=(shell*wt).sum(axis=(-2,-1)).reshape(len(shell),-1)
        self.deep=np.repeat(self.xe[:-1]>=1,self.nj)
        self.l2mean=summed(wt*period*l2)/H
        return self
    def at_r(self,r,order=14):
        """Velocity-space integral of a thermal basis and its moments at given r."""
        t,w=rule(order);y=self.m.psi(r)
        lo=self.xe[:-1];dx=np.maximum(0,np.minimum(y,self.xe[1:])-lo)
        x=lo[:,None]+dx[:,None]*t
        lmin,lmax=self.m.bounds(x);v2=2*np.maximum(0,y-x)
        cap=np.maximum(r*r*v2,np.finfo(float).tiny)
        l2=lmin[:,:,None]+(lmax-lmin)[:,:,None]*self.ue
        cos=np.sqrt(np.maximum(0,1-l2/cap[:,:,None]))
        gap=-np.diff(cos,axis=-1);mom=-np.diff(cos**3,axis=-1)/3
        f=4*PI*dx[:,None]*w*np.sqrt(v2)*F0*np.exp(x)
        def add(a):return np.sum(f[:,:,None]*a,axis=1).ravel()
        return np.asarray([add(gap),add(mom*v2[:,:,None]),add((gap-mom)*v2[:,:,None]),
                    add(gap*x[:,:,None]),add(gap*np.exp(-x[:,:,None])/F0)])
    def geometry(self,order=16):
        self.orbit_measure(order)
        t,w=rule(9);geo=[]
        for rl,rh in zip(self.re[:-1],self.re[1:]):
            radii=(rl**3+(rh**3-rl**3)*t)**(1/3)
            geo.append(sum(wt*self.at_r(r,order) for r,wt in zip(radii,w)))
        self.geo=np.asarray(geo);self.vol=4*PI*np.diff(self.re**3)/3
        return self

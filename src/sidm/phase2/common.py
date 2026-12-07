"""Shared units, Cartesian collision primitives and reproducible sampling."""
from functools import lru_cache
from pathlib import Path
import csv
import numpy as np
from scipy.special import roots_legendre
from scipy.stats import qmc

from sidm.paths import run_root
ROOT = run_root("phase2")
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
from sidm.constants import PI, TAU, F0, K, Q0
A0 = 8*np.sqrt(2)/(3*PI)

def save_rows(name, rows):
    with (DATA/(name+'.csv')).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load_rows(name):
    with (DATA/(name+'.csv')).open() as handle:
        return list(csv.DictReader(handle))

def sample(stream, replicate, level, dim):
    seed = np.random.SeedSequence([631704, stream, replicate]).generate_state(1)[0]
    return qmc.Sobol(dim, scramble=True, seed=int(seed)).random_base2(level)

def mean_se(values):
    v=np.asarray(values)
    return v.mean(axis=0),v.std(axis=0,ddof=1)/np.sqrt(len(v))

@lru_cache(None)
def leg(n):
    return roots_legendre(n)

def rule(a,b,n):
    x,w=leg(n)
    return .5*(a+b)+.5*(b-a)*x,.5*(b-a)*w

def direction(cosine, phi):
    sine=np.sqrt((1-cosine)*(1+cosine))
    return np.stack((sine*np.cos(phi),sine*np.sin(phi),cosine),axis=-1)

def norm2(v):
    return np.einsum('...i,...i->...',v,v)

def scatter(v,w,axis):
    center=.5*(v+w)
    rel=np.sqrt(norm2(v-w))
    off=.5*rel[...,None]*axis
    return center+off,center-off,rel

def invariants(v,r):
    return 1/r-.5*norm2(v), r*np.hypot(v[...,0],v[...,1])

def channels(v,w,y):
    """All input types. Degenerate Vq=0 gives two equal final energies."""
    center=.5*(v+w)
    diff=.5*(v-w)
    d=np.sqrt(norm2(center)*norm2(diff))
    m=y-.5*(norm2(center)+norm2(diff))
    b=np.divide(m,d,out=np.zeros_like(np.asarray(m,dtype=float)),where=d>0)
    two=np.where(d>0,np.clip(b,0,1),m>0)
    none=np.where(d>0,np.clip(-b,0,1),m<=0)
    return two,1-two-none,none

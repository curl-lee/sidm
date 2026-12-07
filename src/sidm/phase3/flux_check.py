"""Independent radial energy-exchange integrals, with finite-cell reconstruction error."""
import numpy as np
from .analyze import read,grid_for,rowsave
from .phase_space import DATA
from .collision_operator import scattering_batches,selected
def run():
    rows=[]
    for tag in ['A_main','A_fine']:
        d=read(tag);gr=grid_for(d);ids=[7,12,16,27];h=d['hs'][ids]
        stored=d['vol'][None,:]*((d['dN'][ids]/d['H'])@d['geo'][:,3,:].T)
        vals=[]
        for seed in [192,271,374,499,581,643]:
            rad=np.zeros_like(stored)
            for batch in scattering_batches(gr,20,seed):
                r,ini,out,wt,_,_=selected(gr,*batch)
                ii,ei,ji,_=ini;oo,eo,jo,_=out;sh=np.searchsorted(d['re'],r)-1
                delta=(np.maximum(eo,0)-np.maximum(ei,0)).sum(1)
                for j,q in enumerate(h):
                    v=np.r_[q,1.][ii].prod(1)
                    rad[j]+=np.bincount(sh,wt*delta*v,minlength=len(d['r']))
            vals.append(np.cumsum(stored-rad,axis=1))
        vals=np.asarray(vals);mu=np.mean(vals,0);err=vals.std(0,ddof=1)/np.sqrt(len(vals))
        for i,ii in enumerate(ids):
            for j,r in enumerate(d['re'][1:]):
                rows.append(dict(tag=tag,T=d['times'][ii],R=r,L=mu[i,j],se=err[i,j]))
    rowsave('flux_reconstruction',rows)
if __name__=='__main__':run()

"""Persist the sparse main-model operators and recover gain-only daughter yields."""
import numpy as np
from scipy import sparse
from .phase_space import DATA
from .analyze import read,grid_for
from .collision_operator import Kernel,CH,MET

def save(name,kernel):
    blocks=[sparse.vstack((op,diag),format='csr') for op,diag in zip(kernel.ops,kernel.diags)]
    mat=sparse.vstack(blocks,format='csr')
    np.savez_compressed(DATA/f'kernel_{name}.npz',columns=kernel.columns,data=mat.data,
                        indices=mat.indices,indptr=mat.indptr,n=kernel.grid.n,labels=CH,metrics=MET)

def load_kernel(name):
    """Return a ready-to-integrate Grid and Kernel, using the thermal measures of the run."""
    d=read(name+'_main');gr=grid_for(d);gr.H=d['H'];gr.meanE=d['meanE'];gr.deep=d['deep']
    with np.load(DATA/f'kernel_{name}.npz') as ar:
        n=gr.n;cols=ar['columns'];raw=sparse.csr_matrix((ar['data'],cols[ar['indices']],ar['indptr']),
                   shape=(6*(n+len(MET)),1+n+n*(n+1)//2))
    ker=Kernel.__new__(Kernel);ker.grid=gr;ker._from_matrix(raw)
    return gr,ker

def daughter_column(kernel,channel,parents):
    """Gain per unit of each specified N parent. Identical bb returns the ordered-pair kernel
    (the master equation uses one half times the sum over ordered pairs). Rows are counts
    per daughter cell, not divided by daughter area. Empty parents return a seed source."""
    c=CH.index(channel);n=kernel.grid.n;H=kernel.grid.H;ij=sorted(parents)
    expected=0 if c==0 else (1 if c in [1,2,3] else 2)
    if len(ij)!=expected or any(j<0 or j>=n for j in ij):raise ValueError('invalid parent tuple for channel')
    if not ij:col=0;factor=1.
    elif len(ij)==1:col=1+ij[0];factor=1/H[ij[0]]
    else:
        j,k=ij;col=1+n+k*(k+1)//2+j
        factor=(2. if j==k else 1.)/(H[j]*H[k])
    where=np.searchsorted(kernel.columns,col)
    if where==len(kernel.columns) or kernel.columns[where]!=col:return np.zeros(n),0.,np.zeros(3)
    ledger=kernel.diags[c].getcol(where).toarray().ravel()*factor
    gain=kernel.ops[c].getcol(where).toarray().ravel()*factor;rate=ledger[0]
    for j in ij:gain[j]+=rate
    return gain,rate,ledger[1:4]

def run():
    for name in 'ABC':
        d=read(name+'_main');gr=grid_for(d);gr.H=d['H']
        ker=Kernel(gr,21,3041);save(name,ker);_,loaded=load_kernel(name)
        np.testing.assert_allclose(loaded.channel_rates(d['hs'][-1]),d['rates'][-1],rtol=1e-11,atol=2e-12)
if __name__=='__main__':run()

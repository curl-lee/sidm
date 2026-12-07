"""SSPRK3 stage quadrature of event, loss and moment ledgers."""
import numpy as np
from .analyze import read,grid_for,rowsave
from .phase_space import DATA
from .collision_operator import Kernel,CH,MET
from .evolution_solver import evolve
def run():
    tables=[]
    for name in 'ABC':
        d=read(name+'_main');gr=grid_for(d).orbit_measure(14);ker=Kernel(gr,21,3041)
        h,_,_,vals=evolve(gr,ker,integrate_events=True)
        difference=np.max(abs(h-d['hs']));assert difference<3e-8
        for T,block,state in zip(d['times'],vals,h):
            for lab,arr in zip(CH,block):
                tables.append(dict(model=name,T=T,channel=lab,**dict(zip(MET,arr))))
        n=h@gr.H;sub=vals[:,0,0]-vals[:,1,0]+vals[:,3,0]-vals[:,4,0]-vals[:,:,1:4].sum((1,2))
        assert max(abs(n-sub))<1e-8
    rowsave('cumulative_budgets',tables)
if __name__=='__main__':run()

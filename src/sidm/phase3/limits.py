"""First sampled threshold crossings and outer boundary supply under the adopted C bath."""
from sidm.paths import physical_config
import json
import numpy as np
from .analyze import read,rowsave
from .phase_space import ROOT,F0,PI
from .physical import G,MS,GEV,GYR
def run():
    d=read('C_main');cfg=json.loads((physical_config()).read_text());rows=[];ss=[]
    rt=d['rates'];demand=-rt[:,:,12].sum(1);supply=8*PI**2*F0*8**2*(1+1/8)
    for name,M,rho,s in cfg['systems']:
        rh=G*M*MS/(s*1e5)**2;rho*=GEV;eta=rho*rh**3/(M*MS)
        free8=eta*np.dot(d['nu'],d['vol'])
        for cr in cfg['cross_section_cm2_g']:
            k=rho*cr*rh;tau=1/(rho*cr*s*1e5)/GYR
            series={'max_orbit_probability':k*d['p_over_kappa'].max(1),'fly_depth':k*d['fly_over_kappa'],
                    'bound_gravity':eta*(d['hs']@d['H']),'bound_plus_free_gravity':eta*(d['hs']@d['H'])+free8}
            for key,arr in series.items():
                for lv in [.01,.1,1]:
                    ii=np.flatnonzero(arr>=lv);T=d['times'][ii[0]] if len(ii) else np.nan
                    rows.append(dict(system=name,cross=cr,diagnostic=key,threshold=lv,
                             first_saved_T=T,first_saved_Gyr=T*tau,peak=arr.max()))
            ss.append(dict(system=name,cross=cr,outer_free_in_per_T=supply/k,
                     net_free_draw_T100=demand[-1],fraction_outer_in_T100=k*demand[-1]/supply,
                     collisionless_direct_center=8*PI**2*F0*.02**2*(1+1/.02)/k))
    rowsave('physical_crossings',rows);rowsave('external_supply',ss)
if __name__=='__main__':run()

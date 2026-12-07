"""Dimensionful mappings, with boundary, orbital and self-gravity qualifications."""
from sidm.paths import physical_config
import json
from sidm.units import G_CGS
from sidm.units import SOLAR_MASS
from sidm.units import PARSEC
from sidm.units import GEV_MASS
import numpy as np
from scipy.integrate import trapezoid
from .phase_space import ROOT,DATA,PI,rule
from .analyze import read,at_time,cumulative,rowsave,grid_for
from .diagnostics import projection,actual_bath
G=G_CGS;MS=SOLAR_MASS;PC=PARSEC;GEV=GEV_MASS
GYR=365.25*86400*1e9;LIGHT=2.99792458e10;RAD=180/PI*3600*1e6
def first_crossing(ts,v,threshold=1):
    k=np.flatnonzero(v>=threshold)
    if not len(k):return np.nan
    i=k[0]
    return ts[i] if i==0 else ts[i-1]+(ts[i]-ts[i-1])*(threshold-v[i-1])/(v[i]-v[i-1])
def stationary_time(d):
    N=d['hs']*d['H'];mass=N.sum(1);be=N@d['meanE'];dn=d['dN'][1:];dens=(dn/d['H'])@d['geo'][:,0,:].T
    okay=(abs(dn).sum(1)/mass[1:]<.001)&((abs(dens)@d['vol'])/mass[1:]<.001)&(abs(dn@d['meanE'])/be[1:]<.001)
    return next((t for i,t in enumerate(d['times'][1:]) if t<=d['times'][-1]/2 and okay[i:].all()),np.nan)
def run():
    cfg=json.loads((physical_config()).read_text());d=read('C_main');g=grid_for(d);ts=d['times'];H=d['H'];re=d['re']
    dtime=stationary_time(d);nfin=d['hs'][-1]@H
    qt,w=rule(64);orbphase=2*PI*qt;ecc=cfg['example_tracer_e'];rad=cfg['example_tracer_a_rh']*(1-ecc**2)/(1+ecc*np.cos(orbphase))
    radii=np.array([.03,.05,.1,.2,.3,.4,.5,.8,1,1.5,2,3,5,7])
    vel=np.array([g.at_r(r,60)[0] for r in radii]);free=np.array([actual_bath(g,r) for r in radii])
    neq=d['hs']@vel.T/free
    eqT={r:first_crossing(ts,neq[:,j]) for j,r in enumerate(radii)}
    rowsave('density_equality_C',[dict(R=r,T_equal=eqT[r],peak=neq[:,j].max()) for j,r in enumerate(radii)])
    systems=[];ages=[];profile=[];results=[];remote=[];xi=np.geomspace(.021,8,61)
    hmax=max(1,d['hs'].max());nu_bound=hmax*np.exp(1/.35)*(np.sqrt(2/.35)+np.sqrt(8/PI))
    max_flight=2*PI*8**1.5
    max_w_time=max(2*PI*2.3**1.5,8*np.sqrt(2)/np.sqrt(2-4/2.3))
    for name,mass,rho,s in cfg['systems']:
        M=mass*MS;rho*=GEV;s*=1e5;rh=G*M/s**2;unit=rho*rh**3/MS;eta=unit/mass
        for cross in cfg['cross_section_cm2_g']:
            kap=rho*cross*rh;tau=1/(rho*cross*s)/GYR
            systems.append(dict(system=name,cross=cross,rh_pc=rh/PC,tau_Gyr=tau,bath_pair_Gyr=np.sqrt(PI)*tau/4,
                    kappa=kap,eta_g=eta,relax_Gyr=dtime*tau,T_relax=dtime,t95_Gyr=tau*first_crossing(ts,(d['hs']@H)/nfin,.95),
                    eq_R03_Gyr=tau*eqT[.3],eq_R05_Gyr=tau*eqT[.5],eq_R1_Gyr=tau*eqT[1.],
                    formal_sat_Msun=nfin*unit,formal_sat_frac=nfin*eta,flight_bound_over_tau=max_flight*kap,
                    flight_opacity_bound=max_w_time*nu_bound*kap))
            for age in cfg['ages_Gyr']:
                T=age/tau;h=at_time(ts,d['hs'],T);N=h*H;n=N.sum();sh=d['orad']@h
                cum=cumulative(re,sh,1);pcoef=at_time(ts,d['p_over_kappa'],T);inc=at_time(ts,d['incidence'],T)
                fly=kap*at_time(ts,d['fly_over_kappa'],T)
                frac=[N[kap*pcoef>z].sum()/n for z in [.01,.1,1]]
                peakgrav=eta*n
                mfree=eta*cumulative(re,d['nu']*d['vol'],8)
                baseline=d['dN'][0].sum()*T
                m0r=cumulative(re,d['orad']@(d['dN'][0]/H),1.)*T
                # Infinite mixing-region seed profile within R=1 (prior formula).
                seedinf=32*PI**2/9/PI**2*2**1.5*T
                i=np.searchsorted(np.cumsum(sh),n/2);r50=(re[i]**3+(n/2-sh[:i].sum())/sh[i]*np.diff(re**3)[i])**(1/3)
                e2d,m2d=projection(re,sh,[1.]);alpha=4*s*s/LIGHT**2*eta*m2d[0]*RAD
                prec=2*PI/ecc*eta*np.dot(w,cumulative(re,sh,rad)*np.cos(orbphase))*RAD
                surf=e2d[0]*rho*rh;dl,ds=np.array(cfg['illustrative_lens_kpc'])*1000*PC
                s_crit=LIGHT**2/(4*PI*G)*ds/(dl*(ds-dl));pmax=kap*pcoef.max()
                ages.append(dict(system=name,cross=cross,age_Gyr=age,T=T,time_mode='stationary_extension' if T>100 else 'integrated_interpolation',
                        Mb_Msun=n*unit,M1_Msun=cum*unit,R50_pc=r50*rh/PC,suppression_vs_Case0=n/baseline,
                        M1_vs_same_case0=cum/m0r,M1_vs_infinite_seed=cum/seedinf,orbit_scat_Gyr=tau*n/(N@inc),
                        gravity_max=peakgrav,bath_Mwithin8_overM=mfree,fly_opacity=fly,Pmax=pmax,
                        mass_P001=frac[0],mass_P01=frac[1],mass_P1=frac[2],period_long_fraction=N[kap*d['period']>T].sum()/n,
                        prompt_upper_tau=max_w_time*nu_bound*kap,accel1=cum*eta,Sigma1_g_cm2=surf,M2D1_Msun=m2d[0]*unit,
                        deflect1_uas=alpha,delta_omega_uas_orbit=prec,k_lens_example=surf/s_crit,
                        circular_speed_fraction1=np.sqrt(1+cum*eta)-1 if cum*eta>1e-8 else cum*eta/2))
                loc=vel@h
                for r,rr,ff in zip(radii,loc,free):
                    profile.append(dict(system=name,cross=cross,age_Gyr=age,R=r,r_pc=r*rh/PC,
                              rho_b_GeV_cm3=rr*rho/GEV,bound_to_free=rr/ff,Mbound_Msun=unit*cumulative(re,sh,r)))
                if cross==1 and age==10:
                    sf,proj=projection(re,sh,xi)
                    for z,y,wj in zip(xi,sf,proj):
                        results.append(dict(system=name,R=z,Sigma_g_cm2=y*rho*rh,M2D_Msun=wj*unit,
                            M3D_Msun=cumulative(re,sh,z)*unit,deflection_uas=4*s*s/LIGHT**2*eta*wj/z*RAD))
    rowsave('physical_systems',systems);rowsave('physical_ages',ages);rowsave('physical_profiles',profile);rowsave('projected_profiles',results)
    for name in ['B_main','B_fine','B_cut006','C_main']:
        v=read(name);sg=grid_for(v);rh=(G*4.3e6*MS/(150e5)**2)/PC;a=.0006/rh;b=.0094/rh
        if sg.m.name=='C':n=0.
        else:
            rr=a+(b-a)*qt
            n=4*PI*(b-a)*sum(w*rr**2*np.array([sg.at_r(z,60)[0]@v['hs'][-1] for z in rr]))
        remote.append(dict(model=name,T=100,r_peri_pc=.0006,r_apo_pc=.0094,annular_Msun=n*(100*GEV)*(rh*PC)**3/MS))
    rowsave('S2_annulus_bench',remote)
if __name__=='__main__':run()

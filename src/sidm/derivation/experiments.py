"""Deterministic profile, normalization and residence experiments used in the paper."""
from pathlib import Path
import csv, json
from sidm.units import G_CGS
from sidm.units import SOLAR_MASS
from sidm.units import GEV_MASS
from sidm.units import AU_CGS
import numpy as np
from scipy.integrate import solve_ivp, quad
from .radial import *
from .incoming_quadrature import incoming_quadrature

from sidm.paths import run_root
ROOT = run_root("derivation")
OUT=ROOT/'results'
SOLAR_R=6.957e10/AU_CGS
MODELS={'shell':(.02,1.,np.inf),'short':(.02,.3,np.inf),'large':(.02,3.,np.inf),
        'halo1':(.02,1.,1.),'halo2':(.02,1.,2.),'solar1':(SOLAR_R,1.,np.inf),
        'solar10':(SOLAR_R/10,1.,np.inf),'massive':(.01,1.,np.inf)}
CASES={'solar1':(1,1),'solar10':(1,10),'massive':(1.e4,100)}
G=G_CGS; MSUN=SOLAR_MASS; AU=AU_CGS; YR=31557600.
GEV=GEV_MASS; MASS=100*GEV; RHO=.4*GEV; S=1.5e7
QNUM=RHO**2/(PI**2*MASS*S**2) # sigma/m=1 cm²/g

def units(name):
    mass, length=CASES[name];length*=AU
    speed=np.sqrt(G*mass*MSUN/length)
    return QNUM*speed**3,length,TAU*length/speed

def emit(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)

def calculate():
    rows=[]
    for name,(R,L,H) in MODELS.items():
        radii=np.unique(np.r_[np.geomspace(.00005,350,183),R,L,.05,.1,.25,.5,1,2,3,10,20,40,80,100,200,1000, H if np.isfinite(H) else L])
        if np.isfinite(H):
            radii=np.unique(np.r_[radii,H*(1-np.geomspace(1e-7,.22,28))])
        for r in radii:
            avg=velocity_rate(r,R,L,H,order=28)
            rows.append(dict(model=name,r=r,rate=avg,ideal=full_rate(r),ratio=avg/full_rate(r)))
    emit('profiles',rows)
    rows=[]
    for name in ['shell','halo1','halo2','solar1','solar10','massive']:
        R,L,H=MODELS[name]
        for r in np.unique(np.r_[np.geomspace(.0005,1000,85),.25,.5,1.,2.,3.,10.]):
            total=orbit_mass(R,L,H,inside=r,order=24)
            rows.append(dict(model=name,r=r,enclosed_rate=total,fraction=total/total_rate(R,L,H)))
    emit('enclosed',rows)
    rows=[]
    for H in [np.inf,1.,2.]:
        for r in [.002,.02,.08,.3,.9,1.,1.8,5.,30.]:
            if r>=H:continue
            for n in [12,24,48,96]:
                v=velocity_rate(r,.02,1,H,order=n)
                s=transfer_rate(r,.02,1,H,order=n)
                rows.append(dict(H=H,r=r,order=n,velocity=v,orbit_kernel=s,relative=s/v-1))
    emit('density_convergence',rows)
    rows=[]
    for H in [np.inf,1.,2.]:
        expected=total_rate(.02,1,H)
        for order in [8,16,32]:
            spatial=density_mass(.02,1,H,order=order);orbit=orbit_mass(.02,1,H,order=order)
            rows.append(dict(H=H,order=order,from_birth=expected,from_orbits=orbit,from_density=spatial,
                             orbit_rel=orbit/expected-1,density_rel=spatial/expected-1))
    emit('totals',rows)
    rows=[]
    for r in np.geomspace(.001,100,21):
        # Integrate all j analytically in the orbital kernel; remaining binding
        # integral is computed numerically using the raw (not normalized) units.
        e,w=intervals([],0,1/r,24)
        orbital=4*PI*np.sum(w*np.sqrt(2*(1/r-e)))
        v=velocity_rate(r,0,np.inf,order=24)
        rows.append(dict(r=r,analytic=full_rate(r),velocity=v,orbit=orbital))
    emit('ideal',rows)
    rows=[]
    for a in [.4,1,3,8]:
        for order in [80,160,320]:
            val=incoming_quadrature(a,n=128,nangle=order)
            rows.append(dict(vesc_over_s=a,order=order,numeric=val,analytic=4/(3*PI)*a**3,relative=val/(4/(3*PI)*a**3)-1))
    emit('collision',rows)
    bins=np.linspace(0,1,31)
    rows=[];summary=[]
    for e in [.25,.65,.9]:
        p=1-e;ap=1+e;j=np.sqrt(1-e*e);edges=p+(ap-p)*bins
        pred=np.diff([radial_cdf(r,1,p) for r in edges])
        def rhs(t,state):
            x,y,vx,vy=state;rr=np.hypot(x,y)
            return [vx,vy,-x/rr**3,-y/rr**3]
        sol=solve_ivp(rhs,(0,TAU),[p,0,0,j/p],dense_output=True,rtol=2e-12,atol=2e-13,method='DOP853',max_step=TAU/280)
        for n in [2048,8192,32768]:
            states=sol.sol((np.arange(n)+.5)*TAU/n)
            rr=np.hypot(*states[:2]);hist=np.histogram(rr,bins=edges)[0]/n
            summary.append(dict(e=e,n=n,analytic_sum=pred.sum(),numerical_sum=hist.sum(),
                                max_cdf_error=max(abs(np.cumsum(hist-pred))),max_bin_error=max(abs(hist-pred))))
            if n==32768:
                for l,h,q,k in zip(edges[:-1],edges[1:],pred,hist):
                    rows.append(dict(e=e,lo=l,hi=h,probability=q,numerical_probability=k))
    emit('residence',rows);emit('residence_convergence',summary)
    rows=[]
    for name in CASES:
        R,L,H=MODELS[name];unit,length,T=units(name)
        total_num=unit*length**3*total_rate(R,L,H)
        for x in [.5,1,2]:
            avgrate=unit*velocity_rate(x,R,L,order=32)
            cum=orbit_mass(R,L,inside=x,order=32)/total_rate(R,L)
            for age in [.1,1,10,100]:
                rows.append(dict(model=name,mass_in_Msun=CASES[name][0],L_AU=length/AU,R_AU=R*length/AU,x=x,r_AU=x*length/AU,
                      t_over_TL=age,t_year=age*T/YR,number_growth_cm3_s=avgrate,nbar_cm3=avgrate*age*T,
                      rhobar_g_cm3=avgrate*age*T*MASS,total_number_s=total_num,total_mass_g_s=total_num*MASS,
                      total_mass_g=total_num*MASS*age*T,mean_enclosed_g=cum*total_num*MASS*age*T,fraction=cum))
    emit('physical_cases',rows)
    checks={}
    for tag,lr in {'core':(.00005,.0005),'middle':(.06,.2),'outer':(20,100),'far':(200,1000)}.items():
        x=np.geomspace(*lr,13);y=[velocity_rate(r,.02,1,order=36) for r in x]
        checks[tag+'_log_slope']=np.polyfit(np.log(x),np.log(y),1)[0]
    checks['ideal_log_slope']=np.polyfit(np.log(np.geomspace(.001,100,21)),
        np.log([velocity_rate(r,0,np.inf,order=24) for r in np.geomspace(.001,100,21)]),1)[0]
    (OUT/'slopes.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
if __name__=='__main__':calculate()

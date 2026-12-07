"""Exact Kepler characteristics integrated by independently scrambled Sobol rules."""
import csv
import numpy as np
from scipy.stats import qmc
from .radial import *
from .experiments import MODELS, CASES, emit, OUT, units, MASS, AU

SEED=18062026
RATIOS=np.array([.1,1.,10.,100.])
EDGES=np.r_[0.,10**(np.arange(-30,25)/10),np.inf]
LEVELS=(13,15,17)
REPEATS=8

def samples(rep,level,dim,stream):
    seed=np.random.SeedSequence([SEED,stream,rep]).generate_state(1)[0]
    return qmc.Sobol(d=dim,scramble=True,seed=int(seed)).random_base2(level)

def histogram(radii,level):
    size=2**level
    return np.histogram(radii[:size],EDGES)[0]/size

def forward():
    rows=[];checks=[]
    for name in ['shell','solar1','solar10','massive']:
        R,L,_=MODELS[name];source=total_rate(R,L)
        batches={}
        for rep in range(REPEATS):
            u=samples(rep,max(LEVELS),4,11)
            r0=(R**1.5+u[:,0]*(L**1.5-R**1.5))**(2/3)
            a,p,phase=source_state(r0,np.cbrt(u[:,1]),2*u[:,2]-1)
            freq=a**(-1.5)
            for ratio in RATIOS:
                time=TAU*ratio;sample_age=time*u[:,3]
                for kind,tau in [('cohort',time),('accumulated',sample_age)]:
                    radii=radius_from_mean(phase+freq*tau,a,p)
                    for level in LEVELS:
                        key=(ratio,kind,level)
                        batches.setdefault(key,[]).append(histogram(radii,level))
        for (ratio,kind,level),reps in batches.items():
            reps=np.array(reps);mean=reps.mean(0);se=reps.std(0,ddof=1)/np.sqrt(REPEATS)
            cum=reps.cumsum(axis=1);cumerr=cum.std(0,ddof=1)/np.sqrt(REPEATS)
            if name=='shell':
                checks.append(dict(model=name,ratio=ratio,kind=kind,level=level,
                    outside_L=1-cum.mean(0)[np.where(EDGES[1:]==1)[0][0]],
                    se_outside_L=cumerr[np.where(EDGES[1:]==1)[0][0]],
                    all_shells=mean.sum()))
            if level!=max(LEVELS):continue
            for i,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
                volume=4*PI/3*(hi**3-lo**3)
                rows.append(dict(model=name,t_over_TL=ratio,kind=kind,lo=lo,hi=hi,
                         probability=mean[i],se_prob=se[i],density_rate=source*mean[i]/volume,
                         density_rate_se=source*se[i]/volume,cumulative=cum[:,i].mean(),se_cumulative=cumerr[i]))
        print('propagated',name,flush=True)
    emit('finite_shells',rows);emit('finite_convergence',checks)

def backward_checks():
    values=[];phys=[]
    for group,R,L,H,lo,hi,ratio in [
      ('total',.02,1,np.inf,0,None,.1),('total',.02,1,np.inf,0,None,1.),
      ('total',.02,1,1.,0,None,1.),('total',.02,1,2.,0,None,1.),
      ('shell',.02,1,np.inf,1,10**.1,.1),('shell',.02,1,np.inf,1,10**.1,1),
      ('shell',.02,1,np.inf,1,10**.1,10),('shell',.02,1,np.inf,1,10**.1,100),
      ('shell',.02,1,np.inf,10**.3,10**.4,1)]:
        time=ratio*TAU
        if hi is None:hi=min(H,front(R,L,time)[1])
        unit=total_rate(lo,hi);pred=total_rate(R,L,H);batches={n:[] for n in LEVELS}
        for rep in range(REPEATS):
            u=samples(rep,max(LEVELS),3,22)
            r=(lo**1.5+u[:,0]*(hi**1.5-lo**1.5))**(2/3)
            growth,acc=backward_values(r,np.cbrt(u[:,1]),2*u[:,2]-1,time,R,L,H)
            for n in LEVELS:
                batches[n].append([x[:2**n].mean()*unit/pred for x in (growth,acc)])
        for n,vals in batches.items():
            vals=np.array(vals);mean=vals.mean(0);se=vals.std(axis=0,ddof=1)/np.sqrt(REPEATS)
            values.append(dict(group=group,H=H,lo=lo,hi=hi,ratio=ratio,level=n,
                         growth_fraction=mean[0],growth_se=se[0],accum_fraction=mean[1],accum_se=se[1]))
    emit('backward_checks',values)
    # Independently report point values in physical units; the mass choice only
    # determines number normalization. Finite shell plots use forward propagation.
    for name in CASES:
        unit,length,T=units(name);R,L,_=MODELS[name]
        for r in [.5,1.,2.]:
            for ratio in RATIOS:
                if r==2 and ratio==.1: # rigorous flight-time support
                    if r>=front(R,L,ratio*TAU)[1]:
                        phys.append(dict(model=name,r_over_L=r,t_over_TL=ratio,n_cm3=0.,rho_g_cm3=0.,growth_cm3_s=0.,n_se=0.,growth_se=0.))
                        continue
                vals=[]
                for rep in range(REPEATS):
                    u=samples(rep,14,2,33)
                    growth,acc=backward_values(r,np.cbrt(u[:,0]),2*u[:,1]-1,ratio*TAU,R,L)
                    vals.append([growth.mean(),acc.mean()])
                m=np.mean(vals,0)*full_rate(r)*unit;se=np.std(vals,axis=0,ddof=1)/np.sqrt(REPEATS)*full_rate(r)*unit
                phys.append(dict(model=name,r_over_L=r,t_over_TL=ratio,n_cm3=m[1]*ratio*T,rho_g_cm3=m[1]*ratio*T*MASS,
                    growth_cm3_s=m[0],n_se=se[1]*ratio*T,growth_se=se[0]))
    emit('physical_exact',phys)

def physical_shells():
    """Convert finite volume integrals and cumulative masses into physical units."""
    with (OUT/'finite_shells.csv').open() as f:
        cells=list(csv.DictReader(f))
    growth={(z['model'],z['t_over_TL'],z['lo']):z for z in cells if z['kind']=='cohort'}
    rows=[]
    for acc in cells:
        name=acc['model']
        if name not in CASES or acc['kind']!='accumulated':continue
        rate=growth[name,acc['t_over_TL'],acc['lo']]
        scale,length,period=units(name)
        age=float(acc['t_over_TL']);sec=age*period
        R,L,H=MODELS[name];mtot=MASS*scale*length**3*total_rate(R,L,H)*sec
        density=scale*sec*float(acc['density_rate'])
        hi=float(acc['hi'])
        rows.append(dict(model=name,t_over_TL=age,r_in_AU=float(acc['lo'])*length/AU,
                  r_out_AU=hi*length/AU,n_cm3=density if np.isfinite(hi) else '',
                  rho_g_cm3=MASS*density if np.isfinite(hi) else '',
                  growth_cm3_s=scale*float(rate['density_rate']) if np.isfinite(hi) else '',
                  n_se=scale*sec*float(acc['density_rate_se']) if np.isfinite(hi) else '',
                  growth_se=scale*float(rate['density_rate_se']) if np.isfinite(hi) else '',
                  enclosed_mass_g=mtot*float(acc['cumulative']),enclosed_se_g=mtot*float(acc['se_cumulative']),
                  total_mass_g=mtot))
    emit('physical_shells',rows)

if __name__=='__main__':
    forward()
    backward_checks()
    physical_shells()

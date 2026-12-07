from pathlib import Path
import json, csv
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import roots_legendre
from .occupation import *

from sidm.paths import run_root
ROOT = run_root("occupation"); OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def write(name, rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Reverse collision integral before either final angular or energy integration.
rows=[]
for aesc in [.3,1.,3.,10.]:
    for fraction in [0.,.2,.6,.9,.99]:
        for order in [24,48,96,192,384]:
            q=reverse_gain_numeric(fraction*aesc,h=aesc*aesc,order=order)
            rows.append(dict(vesc=aesc,v_over_vesc=fraction,order=order,q_numeric=q,q_exact=1/np.pi**2,relative_error=q*np.pi**2-1))
write('gain.csv',rows)

# Independently integrate the delta-reduced radial measure and source interval.
rows=[]
for a in [.06,.2,.5,.7,1.8,5.]:
    for e in [.05,.5,.9,.98]:
        eps=-1/(2*a);j=np.sqrt(a*(1-e*e));T=period(eps)
        whole=radial_time_numeric(eps,j)
        partial=radial_time_numeric(eps,j,.1,1)
        D=float(duty(eps,j)); Jn=16*np.pi**2*j*partial;Ja=float(source_spectrum(eps,j))
        rows.append(dict(a=a,e=e,eps=eps,j=j,g_numeric=16*np.pi**2*j*whole,g_exact=density_of_states(eps,j),g_rel=2*whole/T-1,D_exact=D,D_numeric=2*partial/T,D_abs=2*partial/T-D,J_numeric=Jn,J_exact=Ja,J_scaled_error=(Jn-Ja)/density_of_states(eps,j)))
write('radial_quadrature.csv',rows)

# Independent Newtonian trajectories, source crossing events and residence times.
rows=[]
for a,e in [(.06,.5),(.3,.3),(.15,.6),(.7,.9),(1.8,.7),(2.,.2)]:
    eps=-1/(2*a);j=np.sqrt(a*(1-e*e));rp=a*(1-e);T=period(eps)
    def rhs(t,y):
        r=np.hypot(y[0],y[1]);return [y[2],y[3],-y[0]/r**3,-y[1]/r**3]
    def inner(t,y): return np.hypot(y[0],y[1])-.1
    def outer(t,y): return np.hypot(y[0],y[1])-1.
    sol=solve_ivp(rhs,[0,T],[rp,0,0,j/rp],method='DOP853',rtol=2e-12,atol=2e-13,dense_output=True,events=(inner,outer),max_step=T/300)
    cuts=np.sort(np.r_[0,T,*sol.t_events]);residence=0.
    for l,h in zip(cuts[:-1],cuts[1:]):
        state=sol.sol((l+h)/2);r=np.hypot(*state[:2])
        if .1<=r<=1:residence+=h-l
    ts=np.linspace(0,T,2001);state=sol.sol(ts);rs=np.linalg.norm(state[:2],axis=0)
    energy=np.sum(state[2:]**2,axis=0)/2-1/rs
    rows.append(dict(a=a,e=e,D_exact=float(duty(eps,j)),D_ODE=residence/T,D_error=residence/T-float(duty(eps,j)),relative_energy_drift=float(np.max(abs(energy-eps))/abs(eps))))
write('orbit_ode.csv',rows)

# Phase primitive versus independent uniform backward-time integration.
a=.7;e=.9;eps=-1/(2*a);j=np.sqrt(a*(1-e*e));T=period(eps);D=float(duty(eps,j))
phases=(np.arange(96)+.371)*TWOPI/96

def radius_newton(M):
    M=np.mod(M,TWOPI);E=np.full_like(M,np.pi)
    for _ in range(18): E-= (E-e*np.sin(E)-M)/(1-e*np.cos(E))
    return a*(1-e*np.cos(E))
rows=[]
for tau in [.1,1,10,100,.37,1.37,10.37,100.37]:
    exact=finite_f(phases,tau*T,eps,j)/(tau*T)
    for n in [4096,16384,65536]:
        grid=(np.arange(n)+.5)/n
        radii=radius_newton(phases[:,None]-TWOPI*tau*grid[None,:])
        approx=((radii>=.1)&(radii<=1)).mean(axis=1)
        rows.append(dict(t_over_T=tau,n_time=n,max_abs_error=float(np.max(abs(approx-exact))),phase_mean_exact=float(exact.mean()),D=D,phase_range=float(np.ptp(exact))))
write('finite_time.csv',rows)
# Mean over phase, integer-time identity, and universal oscillation bound.
ph=np.linspace(0,TWOPI,16384,endpoint=False)
phase_rows=[]
for tau in [.01,.1,.37,1,1.37,10,10.37,100,100.37]:
    values=finite_f(ph,tau*T,eps,j)/(tau*T)
    phase_rows.append(dict(t_over_T=tau,phase_average=float(values.mean()),D=D,absolute_mean_error=float(abs(values.mean()-D)),maximum_deviation=float(np.max(abs(values-D))),bound=(1-D)*D/tau))
write('phase_average.csv',phase_rows)

# Global orbit source integral over energy and angular momentum; finite R,L support.
# Split energy where boundary branches exchange. j breakpoints correspond to r=R,L.
def j_integral(E):
    jc=1/np.sqrt(2*E)
    boundaries=[0.,jc]
    for b in [.1,1.]:
        if 1-E*b>0:
            jb=np.sqrt(2*b*(1-E*b))
            if 0<jb<jc:boundaries.append(jb)
    boundaries=sorted(set(boundaries))
    return sum(quad(lambda j:float(source_spectrum(-E,j)),lo,hi,epsabs=2e-8,epsrel=3e-8)[0] for lo,hi in zip(boundaries[:-1],boundaries[1:]))
intervals=[0,.5,1/1.1,1,5,10]
global_numeric=sum(quad(j_integral,l,h,epsabs=3e-7,epsrel=3e-8)[0] for l,h in zip(intervals[:-1],intervals[1:]))

# Six-dimensional phase-volume Monte Carlo; no radial-period formula in sampler.
seed=6172026;nb=12;n=100000;Rsample=2.;volume=total_source(0,Rsample)
Eedges=np.array([.5,.65,.8,1.,1.2]);jedges=np.array([0,.2,.4,.6]);hists=[]
for batch in range(nb):
    rng=np.random.default_rng(np.random.SeedSequence([seed,batch]))
    r=Rsample*rng.random(n)**(2/3)
    v=np.sqrt(2/r)*rng.random(n)**(1/3)
    cos=rng.uniform(-1,1,n)
    E=1/r-v*v/2;jj=r*v*np.sqrt(1-cos*cos)
    hists.append(np.histogram2d(E,jj,bins=(Eedges,jedges))[0]*volume/n)
hists=np.array(hists);avg=hists.mean(axis=0);se=hists.std(axis=0,ddof=1)/np.sqrt(nb)
rows=[]
for i in range(len(Eedges)-1):
    for k in range(len(jedges)-1):
        pred=8*np.pi**2*(jedges[k+1]**2-jedges[k]**2)/2*quad(lambda E:period(-E),Eedges[i],Eedges[i+1])[0]
        rows.append(dict(Elo=Eedges[i],Ehi=Eedges[i+1],jlo=jedges[k],jhi=jedges[k+1],volume_exact=pred,volume_MC=avg[i,k],standard_error=se[i,k],z=(avg[i,k]-pred)/se[i,k]))
write('dos_monte_carlo.csv',rows)
summary=dict(global_numeric=global_numeric,global_analytic=total_source(),global_relative_error=global_numeric/total_source()-1,
             source_total_unit=total_source(),MC_seed=seed,MC_batches=nb,MC_points_per_batch=n,phase_example_D=D,
             radial_tests=24,ODE_tests=6)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

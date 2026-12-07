"""Isotropic strong operator, initial moments and physical scale conversions."""
from sidm.units import G_CGS
from sidm.units import SOLAR_MASS
from sidm.units import PARSEC
from sidm.units import AU_CGS
import numpy as np
from sidm.background import bath_density_ratio
from scipy.optimize import brentq
from .common import K,F0,A0,PI,TAU,save_rows,leg,rule

def focusing(y):
    return bath_density_ratio(y)

def local_times(y):
    """Waterbag diagnostics, time in tau_s; equality times are linear extrapolations."""
    production=A0*y**1.5
    nu=K*(2+12*y/5)
    bb_slope=production*(36/35)*np.sqrt(2*y)
    return focusing(y)/production,nu/bb_slope,nu,bb_slope

def isotropic_coefficients(x,y):
    """L[1], L[x], B[1,1]. f scaled by n_inf/s^3, time scaled by tau_s."""
    k=y-x
    g=2*K*(x-1)
    return np.array([g, g*x+4*K*(-x*x/2+4*k*k/15), 8*PI*(x*x/2-8*k*k/15)])

def inverse_angle_integral(x,y,n):
    """Fixed terminal speed. Independently integrates the reversible collision operator.

    z is the companion's terminal kinetic energy. Angular windows come from both
    initial speeds in the inverse scatter. A tail of 48 thermal energy units is
    retained beyond the last threshold; the discarded integrand decays exponentially.
    """
    v=np.sqrt(2*(y-x)); angles,wa=leg(n)
    points=sorted({0.,x,y,y+x,y+x+48.})
    out=np.zeros(3)
    for lo,hi in zip(points,points[1:]):
        k,wk=rule(lo,hi,n); w=np.sqrt(2*k)[:,None]
        # The mixed initial window vanishes outside |c|<cm; when the companion
        # is unbound the current mixed pair itself guarantees cm=1.
        if v==0:cm=np.ones_like(w)
        else:cm=np.minimum(1.,np.sqrt(np.maximum(0,2*y*(v*v+w*w-2*y)))/(v*w))
        c=cm*angles
        g=np.sqrt(v*v+w*w-2*v*w*c)
        d=.25*g*np.sqrt(v*v+w*w+2*v*w*c)
        m=(y+x-k[:,None])/2
        lower=abs(m)
        width=np.maximum(d-lower,0.)
        pref=np.exp(m-lower)
        f0=pref*(-np.expm1(-width))
        # Integral over reverse mixed states weighted by E_bound=m+t, |m|<t<d.
        f1=(m+lower+1)*f0-pref*width*np.exp(-width)
        measure=4*PI*wk[:,None]*w*g*(cm*wa/2)
        out[0]+=np.sum(measure*F0*f0/d)
        out[1]+=np.sum(measure*F0*f1/d)
        if hi<=y:
            # The constant part of bb<->bb cancels exactly.
            out[2]-=np.sum(measure*np.clip(1-m/d,0,1))
        elif lo>=y:
            out[2]+=np.sum(measure*np.clip(m/d,0,1))
        if lo>=y:
            rel_full=np.sqrt(v*v+w*w-2*v*w*angles)
            loss=np.sum(4*PI*wk[:,None]*w*rel_full*wa/2*F0*np.exp(y-k[:,None]))
            out[:2]-=loss*np.array([1.,x])
    return out

def orbit_bu(a):
    return K*(2+7/(3*a))

def orbit_bb_slope(a,e):
    return A0*np.sqrt(2)/a**2*(6/(5*np.sqrt(1-e*e))-17/80)

def probability_per_orbit(a,e,t,kappa):
    return TAU*kappa*a**1.5*(orbit_bu(a)+t*orbit_bb_slope(a,e))

def physical_tables():
    G,MSUN,PC,YR,GEV=G_CGS,SOLAR_MASS,PARSEC,31557600.,1.78266192163e-24
    cases=[('Sun',1,.4,150),('cluster',1e5,10,20),('IMBH',1e4,10,20),
           ('SgrA',4.3e6,100,150),('dense',1e5,1e3,10)]
    rows=[]
    for tag,mass,rho0,speed in cases:
        rho=rho0*GEV;s=speed*1e5;rh=G*MSUN*mass/s**2
        eta=rho*rh**3/(mass*MSUN)
        for cross in (.1,1.,10.):
            lam=1/(rho*cross);tau=lam/s/YR;kap=rh/lam
            te,tbb,nu,bs=local_times(1)
            # Operational optical depth threshold; full dynamics uses P<<1.
            def logdepth(loga,t):
                return np.log(probability_per_orbit(np.exp(loga),.6,t,kap)/.1)
            outer=np.exp(brentq(lambda l:logdepth(l,0),-60,80))
            b=.01*orbit_bb_slope(1,.6); c=7*K/3
            amin=2*b/(c+np.sqrt(c*c+24*K*b))
            mid=np.log(amin)
            if logdepth(mid,.01)<0:
                outer_seed=np.exp(brentq(lambda l:logdepth(l,.01),mid,80))
                inner_seed=np.exp(brentq(lambda l:logdepth(l,.01),-150,mid))
            else:
                inner_seed=outer_seed=''
            rows.append(dict(system=tag,M_Msun=mass,rho_GeV_cm3=rho0,s_kms=speed,
                             cross_cm2_g=cross,rh_pc=rh/PC,rh_AU=rh/AU_CGS,
                             lambda_pc=lam/PC,tau_Gyr=tau/1e9,kappa=kap,eta_g=eta,
                             bg_pair_time_Gyr=np.sqrt(PI)*tau/4e9,
                             local_bu_ball_Gyr=tau/(nu*1e9),local_bu_peri_Gyr=tau/(K*(2+5+4/3)*1e9),
                             orbit_bu_Gyr=tau/(1e9*orbit_bu(1)),T_orb_yr=TAU*rh/s/YR,
                             linear_eq_rh_Gyr=tau*te/1e9,linear_bb_rh_Gyr=tau*tbb/1e9,
                             linear_eq_point1rh_Gyr=tau*local_times(10)[0]/1e9,
                             linear_bb_orbit_Gyr=tau*orbit_bu(1)/orbit_bb_slope(1,.6)/1e9,
                             P_orbit_initial=probability_per_orbit(1,.6,0,kap),
                             P_orbit_seed_001=probability_per_orbit(1,.6,.01,kap),
                             inner_a_over_rh_seed_001=inner_seed,outer_a_over_rh_seed_001=outer_seed,
                             outer_a_over_rh_initial=outer))
    save_rows('physical_systems',rows)

def radial_tables():
    data=[]
    for r in np.unique(np.r_[np.geomspace(.02,30,150),.1,.4,.5,1.,2.,10.]):
        y=1/r;te,tbb,nu,bs=local_times(y)
        for t in (.002,.01,.04,.1):
            leading=A0*t*y**1.5
            correction=K*(.4*y-1)*t
            data.append(dict(r=r,y=y,time=t,n_u_over_ninf=focusing(y),n_seed=leading,
                seed_over_nu=leading/focusing(y),frac_second_order=correction,
                n_second=leading*(1+correction),collision_parameter=t*nu,
                eq_time_linear=te,bb_same_time_linear=tbb,bu_rate=nu,bb_rate_linear=bs*t,
                orbit_bu_time=1/orbit_bu(r),orbit_bb_time_seed=1/(orbit_bb_slope(r,.6)*t)))
    save_rows('radial_times',data)

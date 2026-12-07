"""Checks of independent measures, invariants, boundaries and normalizations."""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from sidm.microscopic.capture_analytic import *
from sidm.microscopic.capture_numerical import incoming_quadrature
from sidm.microscopic.monte_carlo import collision_batch, local_velocities
from sidm.microscopic.phase_space import *

def test_focusing_measure():
 for a in [.1,1,10]:
  value=np.sqrt(2/np.pi)*quad(lambda t:np.sqrt(a*a+2*t)*np.exp(-t),0,np.inf)[0]
  np.testing.assert_allclose(value,density_ratio(a),rtol=1e-9)

def test_independent_collision_integral():
 for a in [.2,1,5]:
  np.testing.assert_allclose(incoming_quadrature(a,n=96,nangle=320),local_number(a),rtol=5e-7)
  np.testing.assert_allclose(incoming_quadrature(a,b=.4*a,n=96,nangle=160),local_number(.4*a),rtol=1e-7)

def test_collision_conservation():
 b=collision_batch(np.random.default_rng(19247),50000,2)
 assert b['energy_err']<3e-15 and b['momentum_err']<1e-15
 assert np.all((b['x']>-1)&(b['x']<0))
 assert np.all(b['y']**2<=1+b['x']+1e-14)

def test_phase_cells_and_moments():
 x=np.linspace(-1,0,63);y=np.linspace(0,1,59)
 p=joint_cell_prob(x[:-1,None],x[1:,None],y[None,:-1],y[None,1:])
 np.testing.assert_allclose(p.sum(),1,atol=1e-14)
 np.testing.assert_allclose(quad(lambda x:x*px(x),-1,0)[0],-.4,atol=1e-12)
 np.testing.assert_allclose(quad(lambda y:py(y),0,1)[0],1,atol=1e-12)

def test_orbit_time_integral():
 eps=-.7;j=.6;a,e,rp,ra=orbit_elements(eps,j)
 T=2*np.pi*a**1.5
 np.testing.assert_allclose(radial_time(eps,j,0,100),T/2,rtol=1e-10)
 R=float(rp+.1*(ra-rp));L=float(rp+.8*(ra-rp))
 numeric=quad(lambda r:1/np.sqrt(2*(eps+1/r)-j*j/r**2),R,L)[0]
 np.testing.assert_allclose(radial_time(eps,j,R,L),numeric,rtol=1e-10)
 assert global_source(-2,3,.05,1)==0

def test_apocenter_ellipsoid_equivalence():
 rng=np.random.default_rng(316);r=rng.uniform(.01,.99,20000)
 v=rng.normal(size=(len(r),3));v/=np.linalg.norm(v,axis=1)[:,None]
 v*=((rng.random(len(r))**(1/3))*np.sqrt(2/r))[:,None]
 E=np.sum(v*v,axis=1)/2-1/r;j=r*np.linalg.norm(v[:,:2],axis=1)
 _,_,_,apo=orbit_elements(E,j)
 ell=v[:,2]**2+(1-r*r)*np.sum(v[:,:2]**2,axis=1)<=2*(1/r-1)
 assert np.array_equal(apo<=1,ell)
 ie,ia=finite_integrals(0)
 np.testing.assert_allclose(ia/ie,24-16*np.sqrt(2),rtol=1e-12)

def test_zero_and_scaling():
 assert total_mass(RSUN,AU,sigma_m=0)==0
 assert total_mass(RSUN,AU,rho=0)==0
 assert local_number(0)==0
 for kw,power in [('M',1.5),('rho',2),('s',-2),('sigma_m',1)]:
  defaults=dict(M=MSUN,rho=.4*GEV_C2,s=1.5e7,sigma_m=1.)
  v=total_mass(RSUN,AU,**defaults);defaults[kw]*=3
  np.testing.assert_allclose(total_mass(RSUN,AU,**defaults)/v,3**power)
 np.testing.assert_allclose(quad(lambda r:4*np.pi*r*r*local_mass(r),RSUN,AU)[0],total_mass(RSUN,AU),rtol=1e-7)

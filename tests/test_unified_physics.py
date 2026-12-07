"""Cross-stage tests using independent collision and orbit quadratures."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sidm.capture import capture_source, initial_density
from sidm.collision_rates import ejection_rate, self_capture_rate, net_yield
from sidm.diagnostics import reconstruct_density
from sidm.evolution import evolve_distribution
from sidm.phase2 import bb_scattering, bu_scattering
from sidm.phase2.common import scatter
from sidm.phase3.collision_operator import Kernel, CH
from sidm.phase3.evolution_solver import evolve
from sidm.phase3.phase_space import Grid, model
from sidm.phase3.stored_kernels import daughter_column
from sidm.units import scales

def test_source_units_and_binding_scaling():
    assert capture_source(3,2,4) == pytest.approx(18/(16*np.pi**2))
    rr = np.array([.25, 1., 4.])
    assert_allclose(initial_density(np.sqrt(2/rr), 2)/initial_density(np.sqrt(2.), 1), 2*rr**-1.5)

def test_target_yields_and_forward_quadrature():
    for x in (.04, 1., 1.8):
        q = bu_scattering.quadrature(x,2.,180)
        assert_allclose([self_capture_rate(x),ejection_rate(x),net_yield(x)],q[[0,2,4]],atol=8e-7)
    assert net_yield(1.) == 0.
    assert 0 < self_capture_rate(1e-12) < 1e-24
    assert ejection_rate(1,2)==pytest.approx(ejection_rate(1)/2)

def test_initial_evaporation_is_event_weighted():
    m=bb_scattering.quadrature(48)
    assert_allclose(m[[2,3,4]],[6/35,1/3,1/9],rtol=1e-5)
    assert abs(m[6]-m[3]) > .04

def test_single_event_conserves_momentum_energy_and_angular_momentum():
    rng=np.random.default_rng(192)
    v,w,d=rng.normal(size=(3,200,3))
    a,b,_=scatter(v,w,d/np.linalg.norm(d,axis=1)[:,None])
    assert_allclose(a+b,v+w,atol=2e-15)
    assert_allclose((a*a+b*b).sum(1),(v*v+w*w).sum(1),rtol=3e-15)
    r=np.array([2.,.2,1.])
    assert_allclose(np.cross(r,a)+np.cross(r,b),np.cross(r,v)+np.cross(r,w),atol=3e-15)

def test_open_six_channel_number_budget_and_gain_columns():
    g=Grid(model("C"),8,3).geometry(12)
    k=Kernel(g,15,3041)
    op,_,_=k.system(range(6))
    h,_,_,ledger=evolve(g,k,times=np.array([0.,.01,.1]),integrate_events=True)
    for f,book in zip(h,ledger):
        expected=book[:,0]@[1,-1,0,1,-1,0]-book[:,1:4].sum()
        assert_allclose(f@g.H,expected,atol=2e-11)
        rates=k.channel_rates(f)
        assert_allclose((op@k.monomials(f))@g.H,rates[:,0]@[1,-1,0,1,-1,0]-rates[:,1:4].sum(),atol=2e-11)
    for i,(ch,parents) in enumerate(zip(CH,[[],[4],[4],[4],[3,3],[3,4]])):
        gains, rate, losses = daughter_column(k,ch,parents)
        assert gains.min() >= -2e-11*max(1,rate)
        assert gains.sum()+sum(losses) == pytest.approx([1,0,1,2,1,2][i]*rate,abs=2e-10)

def test_explicit_array_initial_state_and_projection():
    g=Grid(model("A"),8,3).geometry(10)
    k=Kernel(g,13,71)
    h,_,_=evolve(g,k,times=np.array([0.,.1]),initial=np.ones(g.n))
    assert_allclose(h,1.,atol=1e-13)
    with pytest.raises(ValueError):
        evolve(g,k,times=np.array([0.]),initial=[-1.]*g.n)
    s=evolve_distribution("C",[0,.1],ne=8,nj=3,level=13)
    rho=reconstruct_density(s,[.01,.3,9])
    assert rho.shape==(2,3) and rho[1,1]>0
    assert_allclose(rho[:,[0,2]],0)
    assert_allclose(s.cell_numbers.sum(1),s.occupation@s.grid.orad.sum(0),rtol=2e-12)

def test_scales_and_input_domains():
    v=scales(1e33,1e-24,1e7,1)
    assert v.tau_s==pytest.approx(1e17)
    assert v.kappa==pytest.approx(v.rh_cm/v.mean_free_path_cm)
    with pytest.raises(ValueError): capture_source(s=0)
    with pytest.raises(ValueError): self_capture_rate(-1)
    with pytest.raises(ValueError): evolve_distribution("B",[1.,.1])

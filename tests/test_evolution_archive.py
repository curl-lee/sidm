"""Regression and physical-invariant checks. Run with Python's unittest discovery."""
import sys,csv,json,unittest
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import erf
from sidm.phase3.phase_space import DATA,Grid,model,kepler_times,kepler_dwell,PI
from sidm.phase3.analyze import read,grid_for
from sidm.phase3.diagnostics import projection
from sidm.phase3.collision_operator import Kernel
from sidm.phase3.evolution_solver import evolve
import pytest
from sidm.phase3 import analyze

DATA = Path(__file__).resolve().parents[1] / "data/reference_results/phase3"

@pytest.fixture(autouse=True)
def reference_directory(monkeypatch):
    monkeypatch.setattr(analyze, "DATA", DATA)

def csvdata(key):
    with (DATA/(key+'.csv')).open() as f:return list(csv.DictReader(f))
class OrbitAndKinematics(unittest.TestCase):
    def test_circle_and_turns(self):
        x=np.array([.5]);j=np.array([1.]);period=2*PI
        self.assertAlmostEqual(float(kepler_dwell(x,j,.5,2)[0]),period)
        for a,b in [(1.,2.),(.5,1.)]:
            self.assertEqual(kepler_dwell(x,j,a,b,'open')[0],0)
            self.assertAlmostEqual(kepler_dwell(x,j,a,b,'closed')[0],period)
        self.assertEqual(kepler_dwell(x,j,1,2,'shell')[0],0)
        self.assertAlmostEqual(kepler_dwell(x,j,.5,1,'shell')[0],period)
        for e in [.3,.96]:
            self.assertLess(abs(kepler_times(x,1-e**2,1-e)[0]),5e-7)
            self.assertAlmostEqual(kepler_times(x,1-e**2,1+e)[0],PI,places=6)
    def test_first_boundary_and_free_cone(self):
        g=Grid(model('C'),12,5);x=np.array([.01,.01,.5,.05,-1.,-1.])
        l2=np.array([.01,.01,.01,.4,.01,.01]);vr=np.array([-1.,1.,1.,-1.,1.,-1.])
        self.assertListEqual(list(g.classify_invariants(x,l2,vr)-g.n),[1,2,1,2,4,0])
    def test_local_forward(self):
        d=json.loads((DATA/'independent_audit.json').read_text())
        self.assertTrue(d['passed']);self.assertLess(max(d['max_conservation']),1e-13)
        self.assertLess(max(abs(float(r['BB_reduced'])-float(r['analytic'])) for r in csvdata('strong_BB')),5e-10)
    def test_density_abel(self):
        a=np.array([0.,1.,2.]);mass=4*PI/3*np.diff(a**3);xi=np.array([0.,.5,1.3,2.,3.])
        sig,m=projection(a,mass,xi);z=np.sqrt(np.maximum(0,4-xi**2))
        np.testing.assert_allclose(sig,2*z);np.testing.assert_allclose(m,4*PI/3*(8-z**3))
    def test_new_small_kernel(self):
        g=Grid(model('A'),8,3).orbit_measure(10);k=Kernel(g,13,871);op,_,_=k.system(range(6))
        self.assertLess(max(abs(op@k.monomials(np.ones(g.n))*g.H)),1e-12)
        zero,_,_=k.system(());self.assertEqual(zero.nnz,0)
        h,_,m=evolve(g,k,times=np.array([0,.01,.1,1]))
        self.assertGreaterEqual(m,0);self.assertGreater(h[-1]@g.H,h[1]@g.H)
class IntegratedData(unittest.TestCase):
    def test_saved_states_and_source_only(self):
        for k in 'ABC':
            d=read(k+'_main');self.assertTrue(np.isfinite(d['hs']).all());self.assertGreaterEqual(d['hs'].min(),0)
            self.assertLess(abs(d['number_defect']).max(),2e-12)
            np.testing.assert_allclose(d['case0']*d['H'],d['times'][:,None]*d['dN'][0],rtol=1e-12,atol=1e-11)
            np.testing.assert_allclose(d['orad'].sum(0),d['H'],rtol=1e-12)
            np.testing.assert_allclose(d['rates'][:,:,4],d['rates'][:,:,13],rtol=2e-11,atol=1e-12)
    def test_balance_and_equilibrium(self):
        a=read('A_main');self.assertLess(np.max(abs(a['eq_residual_groups'])),2e-13)
        self.assertLess(np.max(abs(a['hot'][-1]-1)),1e-12)
        for tag in ['A_fine','D035','D070']:
            d=read(tag);g=grid_for(d);self.assertLess(np.max(abs(d['hs'][-1]-1)),1e-12)
            def rho(r):
                y=g.m.psi(r);return 4*PI*r*r*(np.exp(y)*erf(np.sqrt(y))-2*np.sqrt(y/PI))
            exact=quad(rho,g.m.inner,g.m.outer)[0]
            self.assertLess(abs(d['H'].sum()/exact-1),.002)
        r=csvdata('balance_raw');both=[v for v in r if v['channel']=='all' and v['ne']=='24']
        self.assertLess(float(both[1]['L1']),.6*float(both[0]['L1']))
    def test_order_and_time(self):
        a=read('A_main');z=a['taylor_t'][:4]
        order=[np.polyfit(np.log(z),np.log(a['taylor_error'][:4,j]),1)[0] for j in range(3)]
        np.testing.assert_allclose(order,[2,3,4],atol=.03)
        diff=(abs(a['hs'][1:]-a['time_fine'][1:])*a['H']).sum(1)/(a['hs'][1:]@a['H'])
        self.assertLess(diff.max(),.0001)
    def test_convergence_and_loss(self):
        for k in 'ABC':
            main=read(k+'_main');fine=read(k+'_fine')
            self.assertLess(abs((main['hs'][-1]@main['H'])/(fine['hs'][-1]@fine['H'])-1),.004)
        self.assertLess(abs(read('C_fine')['energy_remap'][-1]),abs(read('C_main')['energy_remap'][-1]))
        mass=[read(k)['metadata'].item() for k in ['B_match025','B_cut006','B_match0016']]
        self.assertTrue(np.all(np.diff([json.loads(m)['mass_T100'] for m in mass])>0))
        for r in csvdata('open_source'):
            self.assertLess(abs(float(r['operator'])-float(r['estimate']))/float(r['se']),3.)
    def test_independent_particles(self):
        for r in csvdata('mc_comparison'):
            if r['level']=='fine' and r['quantity'] in ['N','binding']:
                self.assertLess(abs(float(r['relative'])),.023)
        for k in 'AB':
            self.assertLess(read('particles_'+k+'_fine')['max_probability'],1)
    def test_time_integrated_conservation(self):
        rr=csvdata('cumulative_budgets')
        for k in 'ABC':
            d=read(k+'_main')
            for t,h in zip(d['times'],d['hs']):
                q=[r for r in rr if r['model']==k and float(r['T'])==t]
                event=np.array([float(r['events']) for r in q])
                self.assertLess(abs(event@np.array([1,-1,0,1,-1,0])-sum(float(r[a]) for r in q for a in ('center','outer','cut'))-h@d['H']),1e-8)
    def test_limits_and_physical_units(self):
        q=csvdata('physical_ages');self.assertEqual(len(q),75)
        for r in q:
            self.assertGreater(float(r['M2D1_Msun']),float(r['M1_Msun']))
            self.assertLessEqual(float(r['M1_Msun']),float(r['Mb_Msun']))
        dense=next(r for r in q if r['system']=='dense' and r['cross']=='1' and r['age_Gyr']=='10')
        self.assertGreater(float(dense['bath_Mwithin8_overM']),1)
        c=next(r for r in csvdata('critical_radius') if r['model']=='C' and r['T']=='100.0')
        self.assertTrue(.47<float(c['R_true'])<.48)
        self.assertLess(float(c['R_true']),float(c['R_meanE']))
if __name__=='__main__':unittest.main(verbosity=2)

"""Rebuild diagnostics from forward scattering, reverse angular integrals and orbital averaging."""
import argparse
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtri
from .common import (PI,TAU,F0,K,Q0,DATA,save_rows,load_rows,sample,mean_se,direction,
                    norm2,scatter,invariants,channels,rule)
from . import bu_scattering as bu
from . import bb_scattering as bb
from . import collision_rates as cr
from . import orbital_average as orb
from . import transition_kernel

PAIRS=[
    ('weak',1.,[.7,0,.8],[.3,1.9,.5]),
    ('moderate',1.,[.45,0,.45],[-.4,1.45,.25]),
    ('deep',.5,[.6,0,.7],[.2,2.2,.2])]
def records(rows,kind,ref,m,se,p):
    for i,(val,err,target) in enumerate(zip(m,se,ref)):
        rows.append(dict(case=kind,index=i,level=p,estimate=val,se=err,reference=target))

def local_checks():
    qs=[];mc=[];pairs=[]
    for i,(x,y) in enumerate([(.12,1.),(.35,.6),(.7,1.),(1.,2.),(1.5,2.),(2.4,3.),(.7,2.)]):
        expected=bu.rates(x,y); reps={p:[] for p in (12,14,17)}
        for n in (16,40,96):
            out=bu.quadrature(x,y,n)
            records(qs,f'bu_{x}_{y}',expected,out,np.zeros(5),n)
        for rep in range(10):
            raw=bu.direct_rates(x,y,sample(12+i,rep,17,5))
            for p in reps:reps[p].append(raw[:2**p].mean(0))
        for p,batch in reps.items():records(mc,f'bu_{x}_{y}',expected,*mean_se(batch),p)
    for n in (16,40,96):
        out=bb.quadrature(n)
        records(qs,'bb',np.r_[bb.benchmark(),bb.quadrature(112)[-1]],out,np.zeros(7),n)
    breps={p:[] for p in (12,14,17)}
    ue=np.linspace(0,1,46); spectrum=[]
    for rep in range(10):
        raw,lo,hi=bb.direct(sample(90,rep,17,8))
        for p in breps:breps[p].append(bb.raw_to_metrics(raw[:2**p].mean(0)))
        u=-2*lo[lo<0]; weights=raw[lo<0,0]
        counts=np.histogram(u,bins=ue,weights=weights)[0]
        spectrum.append(counts/counts.sum()/np.diff(ue))
    for p,batch in breps.items():
        records(mc,'bb',np.r_[bb.benchmark(),bb.quadrature(112)[-1]],*mean_se(batch),p)
    s,err=mean_se(spectrum)
    np.savez_compressed(DATA/'bb_spectrum.npz',edges=ue,density=s,se=err)
    for name,r,v0,w0 in PAIRS:
        v=np.array(v0);w=np.array(w0)
        expected=bu.conditional_moments(v,w,r,192)
        by_rep=[]
        for rep in range(10):
            u=sample(100,rep,16,2)
            one,two,_=scatter(v,w,direction(2*u[:,0]-1,TAU*u[:,1]))
            summ=np.zeros(5)
            for a in (one,two):
                eb,j=invariants(a,r); mask=eb>0
                summ+=np.array([mask.sum(),eb[mask].sum(),j[mask].sum(),(j[mask]**2).sum(),
                                (eb>1).sum()])/len(u)
            by_rep.append(summ)
        records(pairs,name,expected,*mean_se(by_rep),16)
    save_rows('local_quadrature',qs);save_rows('local_forward',mc);save_rows('pair_moments',pairs)
    strong=[]
    for x,y in [(.2,1.),(.8,1.),(1.,2.),(1.8,2.),(2.5,3.)]:
        correct=cr.isotropic_coefficients(x,y)
        for n in (24,64,128):
            out=cr.inverse_angle_integral(x,y,n)
            records(strong,f'{x}_{y}',correct,out,np.zeros(3),n)
    save_rows('strong_operator',strong)
    av=[]
    for a in (.1,1.,8.):
        for e in (0.,.6,.95):
            exp=[cr.orbit_bu(a),cr.orbit_bb_slope(a,e)]
            for n in (16,48,128):
                records(av,f'{a}_{e}',exp,orb.average_rates(a,e,n),np.zeros(2),n)
    save_rows('orbit_checks',av)

def projected_moments():
    """Project independent strong inverse integrals onto the density and energy."""
    rows=[]
    for y in (.6,2.5,4.):
        c=np.sqrt(2*y); volume=4*PI*c**3/3
        for n in (16,32,64):
            z,w=rule(0,1,n)
            x=y*(1-z*z)
            strong=np.array([cr.inverse_angle_integral(xx,y,n) for xx in x])
            avg=3*w*z*z
            results=[avg@strong[:,0],volume*(avg@strong[:,2]),volume*((avg*x)@strong[:,2])]
            expected=[2*K*(2*y/5-1),-(6/35)*volume**2*c,(2/105)*volume**2*c**3]
            for name,number,target in zip(('L_density_per_seed','bb_number','bb_binding'),results,expected):
                rows.append(dict(y=y,order=n,quantity=name,estimate=number,reference=target,
                                 scaled_error=abs(number-target)/max(1.,abs(target))))
    save_rows('projected_moments',rows)

def balance():
    y=1.; fscale=np.exp(2*y)/2
    expected_seed=Q0*4*PI/3*(2*y)**1.5
    expected_cap=quad(lambda v:4*PI*v*v*F0*np.exp(y-v*v/2)*bu.rates(y-v*v/2,y)[0],
                      0,np.sqrt(2*y),epsabs=2e-14)[0]
    reps=[];cel=[]; norms=np.zeros(5); prerr=0.; minp=1.;maxp=0.
    for rep in range(12):
        u=sample(180,rep,18,8)
        v,w=ndtri(u[:,:3]),ndtri(u[:,3:6])
        one,two,g=scatter(v,w,direction(2*u[:,6]-1,TAU*u[:,7]))
        wgt=fscale*g
        e1,j1=invariants(v,1.);e2,j2=invariants(w,1.)
        e3,j3=invariants(one,1.);e4,j4=invariants(two,1.)
        before=(e1>0).astype(int)+(e2>0);after=(e3>0).astype(int)+(e4>0)
        counts=np.zeros((3,3))
        np.add.at(counts,(before,after),wgt/len(u))
        reps.append([counts[0,1],counts[1,0],counts[1,2],counts[2,1],
                     counts[0,1]-counts[1,0],counts[1,2]-counts[2,1]])
        box=np.zeros((4,3))
        for sign,e,j in [(-1,e1,j1),(-1,e2,j2),(1,e3,j3),(1,e4,j4)]:
            keep=e>0
            box+=sign*np.histogram2d(e[keep],j[keep]*np.sqrt(2*e[keep]),
                    bins=(np.linspace(0,1,5),np.linspace(0,1,4)),weights=wgt[keep])[0]/len(u)
        cel.append(box)
        p1,pm,p0=channels(v,w,y)
        prerr=max(prerr,np.max(abs(p0+pm+p1-1)))
        minp=min(minp,np.min([p0,pm,p1]));maxp=max(maxp,np.max([p0,pm,p1]))
        delta=(v+w)-(one+two)
        norms=np.maximum(norms,[np.max(abs(delta)),np.max(abs(e1+e2-e3-e4)),
                 np.max(abs(delta[:,:2])),np.max(abs(np.expm1(e1+e2-e3-e4))),
                 abs(counts.sum()-np.mean(wgt))])
    m,se=mean_se(reps);rows=[]
    records(rows,'eq', [expected_seed]*2+[expected_cap]*2+[0.,0.],m,se,18)
    save_rows('balance_channels',rows)
    m,se=mean_se(cel)
    save_rows('balance_cells',[dict(energy_bin=i,circularity_bin=j,residual=m[i,j],se=se[i,j])
                  for i in range(4) for j in range(3)])
    for v,w in [(np.zeros(3),np.zeros(3)),(np.ones(3),-np.ones(3)),(np.ones(3),np.ones(3))]:
        ps=channels(v,w,y);prerr=max(prerr,abs(sum(ps)-1))
    return dict(max_momentum_error=norms[0],max_signed_energy_error=norms[1],
            max_angular_momentum_error=norms[2],max_eq_product_rel=norms[3],
            max_unordered_event_sum_error=norms[4],max_probability_sum_error=prerr,
            min_probability=minp,max_probability=maxp)

def numeric_report(d):
    def vals(name,p,mc=False):
        rows=[r for r in load_rows(name) if int(r['level'])==p]
        if mc:return max(abs(float(r['estimate'])-float(r['reference']))/
                         float(r['se']) for r in rows if float(r['se'])>0)
        return max(abs(float(r['estimate'])-float(r['reference'])) for r in rows)
    d.update(local_quadrature_max_abs=vals('local_quadrature',96),
             inverse_quadrature_max_abs=vals('strong_operator',128),
             orbit_quadrature_max_abs=vals('orbit_checks',128),
             direct_max_z=vals('local_forward',17,True),
             conditional_max_z=vals('pair_moments',16,True),channel_balance_max_z=vals('balance_channels',18,True))
    kr=[r for r in load_rows('kernel_moments') if r['level']=='17' and r['quantity']=='net']
    d['kernel_net_max_z']=max(abs(float(r['estimate'])-float(r['reference']))/float(r['se']) for r in kr)
    d['histogram_vs_direct_max_abs']=max(float(r['sum_hist_max_abs']) for r in kr)
    d['eq_cell_max_z']=max(abs(float(r['residual'])/float(r['se'])) for r in load_rows('balance_cells'))
    d['uniform_inverse_max_z']=max(abs(float(r['uniform_L'])-float(r['uniform_exact']))/
                                   float(r['uniform_se']) for r in load_rows('window_correction'))
    d['projected_moment_max_scaled_error']=max(float(r['scaled_error']) for r in
             load_rows('projected_moments') if r['order']=='64')
    d['kernel_count']=len(kr)
    d['physical_model_rows']=len(load_rows('physical_systems'))
    from scipy.optimize import brentq
    from scipy.special import erf
    d['equilibrium_density_equality_y']=brentq(lambda y:erf(np.sqrt(y))-2*np.sqrt(y/PI)*np.exp(-y)-.5,.1,5)
    tolerances=dict(max_momentum_error=2e-13,max_signed_energy_error=2e-13,max_angular_momentum_error=2e-13,
        max_eq_product_rel=2e-13,max_probability_sum_error=1e-13,max_unordered_event_sum_error=5e-12,
        local_quadrature_max_abs=1e-5,inverse_quadrature_max_abs=1e-5,orbit_quadrature_max_abs=2e-10,
        histogram_vs_direct_max_abs=2e-10,direct_max_z=6,conditional_max_z=6,channel_balance_max_z=6,
        kernel_net_max_z=6,eq_cell_max_z=6,uniform_inverse_max_z=6,projected_moment_max_scaled_error=1e-5)
    d['tolerances']=tolerances
    d['passed']=bool(all(d[k]<tol for k,tol in tolerances.items()) and d['min_probability']>=0 and
                    d['max_probability']<=1 and d['physical_model_rows']==15 and d['kernel_count']==6)
    (DATA/'validation.json').write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(d,indent=2))
    if not d['passed']:raise SystemExit('A numerical check did not meet its recorded tolerance')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reuse-kernels',action='store_true',help='use already generated kernel and window tables')
    args=ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if not args.reuse_kernels:transition_kernel.run()
    cr.physical_tables();cr.radial_tables();local_checks();projected_moments();numeric_report(balance())

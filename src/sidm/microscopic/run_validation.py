"""Reproducible independent quadrature, collision Monte Carlo and integral checks."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import t as student_t
from .capture_analytic import *
from .capture_numerical import incoming_quadrature
from .monte_carlo import collision_batch
from .phase_space import global_source
from sidm.paths import run_root
ROOT = run_root("microscopic"); OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def global_integral(n,R=.05,L=1.):
    z,w=roots_legendre(n); total=0.
    for low,high in zip([0,.5,1,10],[.5,1,10,20]):
        E=low+(z+1)*(high-low)/2; ew=w*(high-low)/2
        for en,weight in zip(E,ew):
            rm=np.clip(.5/en,R,L)
            jmax=np.sqrt(max(2*rm*(1-en*rm),0))
            bounds=[0,jmax]
            for r in [R,L]:
                sq=2*r*(1-en*r)
                if sq>0 and np.sqrt(sq)<jmax: bounds.append(np.sqrt(sq))
            bounds=sorted(bounds)
            val=0.
            for jl,jh in zip(bounds[:-1],bounds[1:]):
                j=jl+(z+1)*(jh-jl)/2
                val+=np.dot(w,global_source(-en,j,R,L))*(jh-jl)/2
            total+=weight*val
    return total

def main():
    rows=[]
    for a in [.1,.2,.5,1.,2.,5.,10.]:
        vals=[incoming_quadrature(a,n=n,nangle=120) for n in [32,64,128,256]]
        ana=local_number(a)
        rows.append(dict(a=a,analytic=ana,q32=vals[0],q64=vals[1],q128=vals[2],q256=vals[3],relative_error=vals[3]/ana-1))
        print('quad',rows[-1],flush=True)
    write_csv('quadrature.csv',rows)
    btest=[]
    for a in [.5,2,5]:
        for ratio in [.2,.5,.8,1.]:
            val=incoming_quadrature(a,b=a*ratio,n=192,nangle=120)
            btest.append(dict(a=a,b_over_vesc=ratio,numerical=val,analytic=local_number(a*ratio),relative_error=val/local_number(a*ratio)-1))
    write_csv('speed_threshold.csv',btest)
    seed=5172026; repeats=12; n=200000; mc=[]; saved=[]
    histx=[];histy=[];histxy=[]; moments=[]; hcuts=[]
    xe=np.linspace(-1,0,31);ye=np.linspace(0,1,31)
    x2=np.linspace(-1,0,16);y2=np.linspace(0,1,16)
    for ia,a in enumerate([.2,.5,1.,2.,5.,10.]):
        estimates=[]; scat=[]; unweighted=[]; ne=0; ee=0.;pe=0.
        for k in range(repeats):
            rng=np.random.default_rng(np.random.SeedSequence([seed,ia,k]))
            b=collision_batch(rng,n,a)
            pref=.5*density_ratio(a)**2
            estimates.append(pref*b['mean_weighted_capture']);scat.append(pref*b['mean_rel'])
            unweighted.append(b['pair_capture_fraction']); ne+=len(b['x'])
            ee=max(ee,b['energy_err']);pe=max(pe,b['momentum_err'])
            if a==2.:
                x,y,wt=b['x'],b['y'],b['weight']; ws=wt.sum()
                histx.append(np.histogram(x,xe,weights=wt)[0]/ws/np.diff(xe))
                histy.append(np.histogram(y,ye,weights=wt)[0]/ws/np.diff(ye))
                histxy.append(np.histogram2d(x,y,[x2,y2],weights=wt)[0]/ws)
                moments.append(np.dot(wt,x)/ws)
                # Radius sampled from shell-source PDF on [eta,1]; exact orbital test.
                eta=.001;z=(eta**1.5+(1-eta**1.5)*rng.random(len(x)))**(2/3)
                E=x/z; J=np.sqrt(2*z)*y
                ecc=np.sqrt(np.clip(1+2*E*J*J,0,1));apo=-(1+ecc)/(2*E)
                hcuts.append([np.dot(wt,E<-1)/ws,np.dot(wt,apo<=1)/ws])
                if k==0: np.savez_compressed(OUT/'mc_samples_a2.npz',x=x,y=y,weight=wt)
        mean=np.mean(estimates);se=np.std(estimates,ddof=1)/np.sqrt(repeats)
        mc.append(dict(a=a,pairs=n*repeats,captured_pairs=ne,analytic=local_number(a),estimate=mean,se=se,
            ci95_half=student_t.ppf(.975,repeats-1)*se,relative_error=mean/local_number(a)-1,
            zscore=(mean-local_number(a))/se,collision_capture_fraction=mean/np.mean(scat),
            particle_pair_capture_fraction=np.mean(unweighted),max_energy_error=ee,max_momentum_error=pe))
        print('MC',mc[-1],flush=True)
    write_csv('monte_carlo.csv',mc)
    probs=joint_cell_prob(x2[:-1,None],x2[1:,None],y2[None,:-1],y2[None,1:])
    hxy=np.array(histxy); se2=hxy.std(axis=0,ddof=1)/np.sqrt(repeats)
    valid=probs>.002
    zvals=(hxy.mean(axis=0)[valid]-probs[valid])/se2[valid]
    np.savez_compressed(OUT/'phase_histograms.npz',xe=xe,ye=ye,hx=np.array(histx),hy=np.array(histy),x2=x2,y2=y2,hxy=hxy,theory_prob=probs)
    theoretical_total=16*np.pi**2/3*2**1.5*2/3*(1-.05**1.5)
    globals_=[global_integral(n) for n in [48,96,192]]
    finite=[]
    for eta in [0,.001,.01,.1,.5]:
        ie,ia=finite_integrals(eta)
        finite.append(dict(eta=eta,energy_integral=ie,apocenter_integral=ia,ratio=ia/ie))
    write_csv('finite_region.csv',finite)
    hc=np.array(hcuts); ie,ia=finite_integrals(.001); den=2/3*(1-.001**1.5)
    checks=dict(seed=seed,repeats=repeats,pairs_per_repeat=n,
       joint_normalization=float(probs.sum()),px_normalization=quad(lambda x:px(x),-1,0)[0],
       py_normalization=quad(lambda y:py(y),0,1)[0],mc_mean_x=float(np.mean(moments)),
       mc_mean_x_se=float(np.std(moments,ddof=1)/np.sqrt(repeats)),theory_mean_x=-.4,
       joint_z_rms=float(np.sqrt(np.mean(zvals*zvals))),joint_cells_compared=int(valid.sum()),joint_max_abs_z=float(np.abs(zvals).max()),
       global_integral_48=globals_[0],global_integral_96=globals_[1],global_integral_192=globals_[2],
       spatial_total=theoretical_total,global_relative_error=globals_[2]/theoretical_total-1,
       exact_apo_limit_ratio=24-16*np.sqrt(2),finite_mc_mean=hc.mean(axis=0).tolist(),
       finite_mc_se=(hc.std(axis=0,ddof=1)/np.sqrt(repeats)).tolist(),finite_analytic=[ie/den,ia/den],
       fiducial_total_g_s=total_mass(RSUN,AU),fiducial_total_Msun_Gyr=total_mass(RSUN,AU)*YEAR*1e9/MSUN,
       fiducial_S_1AU=local_mass(AU))
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2),flush=True)
    # TeX tables are generated from the actual results, never manually transcribed.
    tab='\n'.join(f"{r['a']:.1f} & {r['analytic']:.6g} & {r['q256']:.6g} & {r['relative_error']:.2e} \\\\" for r in rows)
    (OUT/'quadrature_table.tex').write_text(tab+'\n')
    tab='\n'.join(f"{r['a']:.1f} & {r['estimate']:.6g} & {r['ci95_half']:.2g} & {100*r['relative_error']:.3f} & {r['zscore']:.2f} \\\\" for r in mc)
    (OUT/'mc_table.tex').write_text(tab+'\n')
if __name__=='__main__': main()

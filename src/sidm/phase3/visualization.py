"""Publication figures drawn exclusively from solver outputs and stated analytic benchmarks."""
import os,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors,ticker
from scipy.special import erf
from .phase_space import DATA,FIG,F0,Q0,PI,rule
from .analyze import read,grid_for
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'axes.titlesize':9.4,'axes.labelsize':8.5,
 'legend.fontsize':7.2,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,
 'grid.linewidth':.5,'lines.linewidth':1.65,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,
 'axes.prop_cycle':matplotlib.cycler(color=['#125769','#d06a32','#57498a','#62923c','#aa4261','#5e747c','#c39019','#333333'])})
C=['#125769','#d06a32','#57498a','#62923c','#aa4261','#5e747c','#c39019']
names=['seed','ejection','exchange','self-capture','evaporation','internal']
A,B,D=[read(k+'_main') for k in 'ABC'];ds={'A':A,'B':B,'C':D}
maps={k:read(k+'_maps') for k in ds}
T=A['times'];idx=lambda tm:np.argmin(abs(T-tm));Tlab=r'$T=t/\tau_s$';Rlab=r'$R=r/r_h$'
def table(file):return list(csv.DictReader(open(DATA/(file+'.csv'))))
def sel(rows,**k):return [r for r in rows if all(str(r[n])==str(v) for n,v in k.items())]
def col(rows,k):return np.array([float(r[k]) for r in rows])
def panels(n=2,m=1,w=7.05,h=None):
    f,ax=plt.subplots(m,n,figsize=(w,h or (2.65 if m==1 else 4.65)),layout='constrained',squeeze=False)
    return f,ax.ravel()
def fmt(ax,x='',y='',logx=False,logy=False):
    ax.set(xlabel=x,ylabel=y)
    if logx:ax.set_xscale('log')
    if logy:ax.set_yscale('log')
def finish(f,axs,key,titles):
    for j,(ax,title) in enumerate(zip(axs,titles)):
        if ax.get_xscale()=='log':ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        if ax.get_yscale()=='log':ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_title('('+chr(97+j)+')  '+title,loc='left',fontweight='normal',pad=6)
    f.savefig(FIG/(key+'.pdf'),bbox_inches='tight',pad_inches=.035);plt.close(f)
def leg(a,**kw):a.legend(frameon=False,handlelength=1.65,**kw)
def pos(z):return np.maximum(z,1e-26)
def num(d):return d['hs']*d['H']
def scalarbar(f,ax,im,lab):
    cb=f.colorbar(im,ax=ax,pad=.025,fraction=.07);cb.set_label(lab,fontsize=7.6)
def fphase(a,d,z,lo=None,hi=None,cmap='viridis',norm=None):
    gr=grid_for(d);edges=d['xe']
    x=np.unique(np.r_[np.concatenate([np.linspace(a,b,11) for a,b in zip(edges[:-1],edges[1:])]),
                      1/(gr.m.outer+gr.m.inner)] if gr.m.name=='C' else
                np.concatenate([np.linspace(a,b,11) for a,b in zip(edges[:-1],edges[1:])]))
    parent=np.clip(np.searchsorted(edges,(x[1:]+x[:-1])/2)-1,0,gr.ne-1)
    ll,lh=gr.m.bounds(x)
    ell=np.sqrt(np.maximum(0,ll[:,None]+(lh-ll)[:,None]*d['ue']))
    xx=np.broadcast_to(x[:,None],ell.shape)
    a.grid(False);im=a.pcolormesh(xx,ell,z.reshape(gr.ne,gr.nj)[parent],shading='flat',cmap=cmap,
                             vmin=lo,vmax=hi,norm=norm,rasterized=True)
    a.plot(x,ell[:,-1],color='#263c49',lw=.65);a.plot(x,ell[:,0],color='#263c49',lw=.65)
    a.axvline(1,color='white',lw=.8,ls=':');fmt(a,r'$x=E/s^2$',r'$\ell=j/(r_hs)$');return im
def cellarea(d):
    gr=grid_for(d);q,w=rule(22);x=d['xe'][:-1,None]+np.diff(d['xe'])[:,None]*q
    l,h=gr.m.bounds(x);js=np.sqrt(l[:,:,None]+(h-l)[:,:,None]*d['ue'])
    return (np.diff(d['xe'])[:,None]*np.einsum('eij,i->ej',np.diff(js,axis=2),w)).ravel()
def heat(f,a,d,z,label,lo=None,hi=None,cmap='viridis',inside=False):
    t=d['times'][1:];te=np.exp(np.r_[np.log(t[0])-(np.log(t[1])-np.log(t[0]))/2,
              (np.log(t[:-1])+np.log(t[1:]))/2,np.log(t[-1])+(np.log(t[-1])-np.log(t[-2]))/2])
    a.grid(False);im=a.pcolormesh(d['re'],te,z[1:],shading='flat',vmin=lo,vmax=hi,cmap=cmap,rasterized=True)
    fmt(a,Rlab,Tlab,True,True);a.set_ylim(t[0],100);scalarbar(f,a,im,label)
    if inside:
        a.set_xlim(.35,2);a.set_xticks([.4,1,2],['0.4','1','2'])
def validation():
    rr=table('source_benchmark');aud=json.loads((DATA/'independent_audit.json').read_text())['forward']
    f,ax=panels()
    for i,model in enumerate(['A_main','B_main']):
        s=sel(rr,model=model);x=col(s,'R');ax[0].plot(x,col(s,'analytic'),color=C[i],label=model[0]+' analytic')
        ax[0].scatter(x,col(s,'solution'),s=14,marker=['o','s'][i],facecolor='white',edgecolor=C[i],label=model[0]+' numerical')
    fmt(ax[0],Rlab,r'$(\partial_T n_b)_0/n_\infty$',True,True);leg(ax[0],ncol=2)
    keys=['Q_bin0','Q_bin1','Q_bin2','cap','eject','meanRel','evRate','evProb','Uesc']
    u=np.arange(len(keys));y=np.array([aud[k]['estimate']/aud[k]['exact'] for k in keys]);e=np.array([aud[k]['se']/abs(aud[k]['exact']) for k in keys])
    ax[1].axhline(0,c='0.45',lw=.7);ax[1].errorbar(u,(y-1)*100,yerr=e*100,fmt='o',ms=3.6,c=C[0],capsize=2)
    ax[1].set_xticks(u,['Q1','Q2','Q3','cap','ej','rel','ev','Pev','U'],rotation=28);fmt(ax[1],'','MC / analytic minus one (%)')
    finish(f,ax,'01_source_rates',['Collisionless injection','Forward-event checks, 1 SE'])
    f,ax=panels();e=A['taylor_error']
    for j in range(3):ax[0].loglog(A['taylor_t'],e[:,j],marker='o',ms=3,label='through order '+str(j+1))
    fmt(ax[0],Tlab,r'$\sum_i H_i |h_i-h_i^{(p)}|/\sum_iH_i$');ax[0].set_xticks([.002,.01,.05],['0.002','0.01','0.05']);leg(ax[0])
    rr=table('balance_raw')
    for k,marker in [('all','o'),('cap_ev','s'),('seed_ej','^'),('exchange','v'),('internal','D')]:
        q=sel(rr,channel=k);ax[1].plot(np.arange(5),col(q,'L1'),marker=marker,ms=3.4,label=k.replace('_',' / '))
    ax[1].set_xticks(range(5),['60/16','60/19','216/19','216/21','384/22'],rotation=18);fmt(ax[1],'cells / log₂(samples)',r'$\sum|\Delta|/\sum(G+L)$',False,True);leg(ax[1],ncol=2)
    finish(f,ax,'02_series_balance',['Early-time remainder, A','Independent one-way balance, A'])
    f,ax=panels(3,w=7.15,h=2.6)
    for k in 'ABC':
        ys=[num(read(k+'_'+v))[-1].sum() for v in ['coarse','main','fine']]
        ax[0].plot([60,216],100*np.abs(np.array(ys[:2])/ys[2]-1),marker='o',ms=3.5,label=k)
    fmt(ax[0],'orbit cells','mass error vs 384 cells (%)',False,True);leg(ax[0])
    for j,(arr,label) in enumerate([(A['time_fine'],'half step'),(A['rk_independent'],'DOP853')]):
        times=T if j==0 else np.array([.1,1.,3.,10.]);comp=A['hs'] if j==0 else A['hs'][[idx(z) for z in times]]
        er=(abs(comp-arr)*A['H']).sum(1)/np.maximum(arr@A['H'],1e-22)
        q=(times>0)&(times<15)&(er>1e-13);ax[1].loglog(times[q],er[q],'o-',ms=2.7,label=label)
    fmt(ax[1],Tlab,'relative state L1');leg(ax[1])
    data=table('mc_comparison')
    for j,k in enumerate('AB'):
        for kind,mark in [('N','o'),('binding','s')]:
            q=sel(data,model=k,level='fine',quantity=kind);ax[2].errorbar(col(q,'T')*(1+(j-.5)*.05),100*col(q,'relative'),yerr=100*col(q,'se')/col(q,'det'),marker=mark,ms=3,lw=.9,c=C[j],ls='-' if mark=='o' else ':',label=k+' '+('N' if mark=='o' else 'E'))
    ax[2].axhline(0,c='0.4',lw=.6);fmt(ax[2],Tlab,'DSMC offset (%)',True);leg(ax[2],ncol=2)
    finish(f,ax,'03_convergence',['Spatial / QMC refinement','Time integrators, A','Independent particles, 1 SE'])
def phase_figs():
    f,ax=panels(2,2,h=4.5);ages=[.01,1,10,100];d=D
    for a,t in zip(ax,ages):
        im=fphase(a,d,np.log10(pos(d['hs'][idx(t)]*d['H']/d['volume'])),-4,0);scalarbar(f,a,im,r'$\log_{10}\widetilde f_b$')
    finish(f,ax,'04_phase_density',[f'C, T = {t:g}' for t in ages])
    f,ax=panels(2,2,h=4.6);N=num(d)
    for a,t in zip(ax[:2],[.1,100]):
        im=fphase(a,d,np.log10(pos(N[idx(t)]/cellarea(d))),-1.5,2.6,'magma');scalarbar(f,a,im,r'$\log_{10}\mathcal{N}_{x\ell}$')
    gr=grid_for(d);xx=(d['xe'][1:]+d['xe'][:-1])/2
    for t in [.1,1,10,100]:
        z=N[idx(t)].reshape(gr.ne,gr.nj).sum(1)/np.diff(d['xe']);ax[2].semilogy(xx,pos(z),label=f'T={t:g}')
    fmt(ax[2],r'$x$',r'$dN_*/dx$');leg(ax[2],ncol=2)
    for k,d1 in ds.items():
        frac=(abs(d1['hs']-d1['energy_only'])*d1['H']).sum(1)/pos(num(d1).sum(1))
        ax[3].loglog(T[1:],pos(frac[1:]),label=k)
    ax[3].set_ylim(1e-4,.3);fmt(ax[3],Tlab,'relative state L1');leg(ax[3])
    finish(f,ax,'05_orbit_spectrum',['C, T = 0.1','C, T = 100','Energy marginal, C','Error of energy-only closure'])
    f,ax=panels(3,h=2.55)
    for j in range(5):
        h=D['case'+str(j)] if j<4 else D['hs'];ax[0].loglog(T[1:],(h@D['H'])[1:],label='case '+str(j),lw=2 if j==4 else 1)
    fmt(ax[0],Tlab,r'$N_*$',True,True);leg(ax[0])
    for k,lin in [('A_main','-'),('B_main','-'),('C_main','-'),('D035','--'),('D070',':')]:
        d=read(k);ax[1].loglog(T[1:],num(d).sum(1)[1:],ls=lin,label=k.split('_')[0])
    fmt(ax[1],Tlab,r'$N_*$');leg(ax[1],ncol=2)
    cuts=[read(v) for v in ['B_cutlarge','B_main','B_cutsmall','B_match025','B_cut006','B_match0016']]
    for t in [1,10,30,100]:
        ax[2].semilogx([q['xe'][0] for q in cuts],[num(q)[idx(t)].sum() for q in cuts],'o-',ms=3,label=f'T={t}')
    ax[2].invert_xaxis();fmt(ax[2],r'$x_{\min}$',r'$N_*$');leg(ax[2],ncol=2)
    finish(f,ax,'06_masses',['Open model C','Boundary dependence','Transparent window B'])
def budget():
    d=D;rt=d['rates'];sgn=np.array([1,-1,0,1,-1,0])
    f,ax=panels()
    for j,k in enumerate(names):ax[0].loglog(T[1:],rt[1:,j,0],label=k)
    ax[0].set_ylim(.001,100);fmt(ax[0],Tlab,'event rate');leg(ax[0],ncol=2)
    for j in [0,1,3,4]:ax[1].semilogx(T[1:],sgn[j]*rt[1:,j,0],label=names[j],color=C[j])
    for j,lab,sty in [(1,'center','--'),(2,'outer',':')]:ax[1].semilogx(T[1:],-rt[1:,:,j].sum(1),ls=sty,c='0.25',label=lab)
    ax[1].semilogx(T[1:],d['dN'][1:].sum(1),c='black',label='net');fmt(ax[1],Tlab,r'$dN_*/dT$');leg(ax[1],ncol=2)
    finish(f,ax,'07_channels',['All event rates, C','Signed particle budget, C'])
    f,ax=panels(3,h=2.7)
    for k,dd in ds.items():
        n=num(dd);ee=n@dd['meanE'];ax[0].loglog(T[1:],ee[1:],label=k);ax[1].semilogx(T[1:],ee[1:]/n[1:].sum(1),label=k)
    fmt(ax[0],Tlab,r'$\mathcal{E}_*$');fmt(ax[1],Tlab,r'$\langle x\rangle_b$');leg(ax[0]);leg(ax[1])
    for j in range(6):ax[2].semilogx(T[1:],rt[1:,j,4],label=names[j],c=C[j],ls='--' if j==5 else '-')
    ax[2].semilogx(T[1:],-rt[1:,:,5:8].sum((1,2)),label='bound exits',c='0.25',ls=':')
    fmt(ax[2],Tlab,r'$d\mathcal{E}_*/dT$');leg(ax[2],ncol=2,loc='upper center',bbox_to_anchor=(.5,-.23),columnspacing=.6,fontsize=6.5)
    finish(f,ax,'08_energy',['Total positive binding','Mean binding','Collisional production, C'])
    f,ax=panels(3,h=2.7);deep=d['deep'];n=num(d)
    for k,mask in [('deep',deep),('weak',~deep)]:ax[0].loglog(T[1:],n[1:,mask].sum(1),label=k)
    fmt(ax[0],Tlab,r'$N_*$');leg(ax[0])
    for i,lab in [(16,'D to W'),(17,'W to D')]:ax[1].semilogx(T[1:],rt[1:,:,i].sum(1),label=lab)
    ax[1].semilogx(T[1:],(rt[1:,:,17]-rt[1:,:,16]).sum(1),ls=':',c='0.25',label='net to D')
    fmt(ax[1],Tlab,'tagged number rate');leg(ax[1])
    for i,lab in [(18,'D to W'),(19,'W to D'),(24,'deep change'),(25,'weak change')]:
        ax[2].semilogx(T[1:],rt[1:,:,i].sum(1),label=lab,ls='--' if i>20 else '-')
    fmt(ax[2],Tlab,'positive-binding rate');leg(ax[2])
    finish(f,ax,'09_pools',['Occupancy on both sides, C','Crossing x = 1, C','Daughter energy and pool budgets'])
def radial_fig():
    f,ax=panels(2,2)
    for j,k in enumerate('ABC'):
        d=ds[k]
        for t in [.01,.1,1,10,100]:ax[j].loglog(d['r'],d['moments'][idx(t),:,0],label=f'{t:g}')
        fmt(ax[j],Rlab,r'$n_b/n_\infty$');leg(ax[j],ncol=3)
        if k=='A':ax[j].set_xticks([.5,1,2,4],['0.5','1','2','4'])
        if k=='B':ax[j].set_xlim(.03,150);ax[j].set_ylim(1e-11,1e2)
    for dk,st in [('A_main','-'),('B_main','-'),('C_main','-'),('D035','--'),('D070',':')]:
        d=read(dk);ax[3].loglog(d['r'],d['moments'][-1,:,0],st,label=dk.split('_')[0])
    rr=np.geomspace(.5,4);y=1/rr
    ax[3].plot(rr,np.exp(y)*erf(np.sqrt(y))-2*np.sqrt(y/PI),c='k',lw=.7,ls=':',label='MB, A')
    ax[3].set(xlim=(.025,8),ylim=(.002,60));fmt(ax[3],Rlab,r'$n_b/n_\infty$');leg(ax[3],ncol=2)
    finish(f,ax,'10_profiles',['A, age T in legend','B, age T in legend','C, age T in legend','Boundaries and cores, T = 100'])
    f,ax=panels(3,h=2.7)
    for k,d in ds.items():
        v=d['moments'][-1,:,0];ax[0].loglog(d['r'],v/d['nu'],label=k);ax[1].loglog(d['re'][1:],np.cumsum(d['shellN'][-1]),label=k)
        ax[2].semilogx(d['r'],maps[k]['alpha'][-1],label=k)
    ax[0].axhline(1,c='0.3',ls=':');ax[0].set(xlim=(.022,8),ylim=(.001,7))
    ax[1].set(xlim=(.03,210),ylim=(.0004,600));ax[2].axhline(.75,c='0.3',ls=':');ax[2].set(xlim=(.035,6.8),ylim=(-.6,4.4))
    for a,label in zip(ax,[r'$n_b/n_u$',r'$M_b(<R)/(\rho_\infty r_h^3)$',r'$\alpha=-d\ln n_b/d\ln R$']):
        fmt(a,Rlab,label);leg(a)
    finish(f,ax,'11_space',['Bound to local free, T = 100','Cumulative mass, T = 100','Local slope, T = 100'])
    f,ax=panels(3,2,w=7.15,h=4.65);d=D;mp=maps['C'];z=d['moments'][:,:,0]
    heat(f,ax[0],d,np.log10(pos(z)),r'$\log_{10} n_b/n_\infty$',-6,1.5)
    heat(f,ax[1],d,np.log10(pos(mp['ratio'])),r'$\log_{10} n_b/n_u$',-6,.6)
    heat(f,ax[2],d,mp['alpha'],r'$\alpha$',-1,4,'coolwarm')
    q=d['regional'][:,:,:,0];norm=q[:,:,3]+q[:,:,1]
    net=np.divide(mp['local_net'],norm,out=np.zeros_like(norm),where=norm>0)
    heat(f,ax[3],d,net,'signed fraction',-.8,.8,'coolwarm',True)
    rat=np.divide(mp['nu_bb'],mp['nu_bu'],out=np.zeros_like(norm),where=mp['nu_bu']>0)
    heat(f,ax[4],d,np.log10(pos(rat)),r'$\log_{10}(\nu_{bb}/\nu_{bu})$',-4,.35,inside=True)
    heat(f,ax[5],d,np.log10(pos(mp['evaporation'])),r'$\log_{10}\mathcal{R}_{ev,*}$',-7,0,inside=True)
    finish(f,ax,'12_regions',['Bound density, C','Local contrast, C','Local slope, C','Self-capture minus ejection','Collisions per bound target','Evaporation per unit volume'])
    f,ax=panels()
    for k,d in ds.items():
        mom=d['moments'][-1];r=d['r'];a=np.sqrt(mom[:,1]/mom[:,0]);b=np.sqrt(mom[:,2]/(2*mom[:,0]))
        ax[0].loglog(r,a,label=k+' radial',c=C['ABC'.index(k)]);ax[0].loglog(r,b,ls='--',label=k+' tang.',c=C['ABC'.index(k)])
        ax[1].semilogx(r,1-(b/a)**2,label=k+' T=100')
    for t,st in [(.1,':'),(1,'--')]:
        m=D['moments'][idx(t)];ax[1].semilogx(D['r'],1-m[:,2]/(2*m[:,1]),ls=st,c=C[3],label=f'C T={t:g}')
    ax[0].set(xlim=(.022,8),ylim=(.14,12));ax[1].set(xlim=(.026,7.5),ylim=(-2.5,1))
    fmt(ax[0],Rlab,r'$\sigma_r/s,\ \sigma_t/(\sqrt{2}s)$');fmt(ax[1],Rlab,r'$\beta$');leg(ax[0],ncol=2);leg(ax[1],ncol=2)
    finish(f,ax,'13_kinematics',['Radial and one tangential component','Velocity anisotropy'])
def validity_figs():
    f,ax=panels(2,2)
    kk=.01;d=D
    im=fphase(ax[0],d,np.log10(pos(kk*d['p_over_kappa'][-1])),-3,0,'viridis');scalarbar(f,ax[0],im,r'$\log_{10}\mathcal{P}$')
    im=fphase(ax[1],d,np.log10(pos(d['incidence'][-1])),-2,1,'plasma');scalarbar(f,ax[1],im,r'$\log_{10}\bar\nu\tau_s$')
    heat(f,ax[2],d,np.log10(pos(kk*maps['C']['P_local'])),r'$\log_{10}\langle\mathcal{P}\rangle_r$',-1.8,-.5)
    for k,dd in ds.items():
        n=num(dd);p=dd['p_over_kappa'][-1]
        cap=np.geomspace(.0001,1,100)
        for lim,sty in [(1,'-'),(.1,'--'),(.01,':')]:
            ax[3].semilogx(cap,((cap[:,None]*p>lim)*n[-1]).sum(1)/n[-1].sum(),c=C['ABC'.index(k)],ls=sty,label=k if lim==1 else None)
    fmt(ax[3],r'$\kappa$',r'fraction with $\mathcal{P}>p$');leg(ax[3]);ax[3].set_ylim(-.04,1.05)
    finish(f,ax,'14_orbit_validity',['C, T = 100, κ = 0.01','Relaxation rate, C, T = 100','Occupation-weighted, C, κ = 0.01','Thresholds 0.01 (⋯), 0.1 (--), 1 (–)'])
    f,ax=panels(3,h=2.65)
    for k,d in ds.items():
        op=d['fly_over_kappa'];ax[0].semilogx(T[1:],op[1:],label=k)
    fmt(ax[0],Tlab,r'$\mathcal{T}_u/\kappa$');leg(ax[0])
    d=D;mb=np.cumsum(d['shellN'],axis=1);heat(f,ax[1],d,np.log10(pos(mb*.0209567651)),r'$\log_{10}[M_b(<R)/M]$',-5,.1)
    raw=table('recent_phase')
    for k in ['A','B','C']:
        q=sel(raw,model=k,kappa='1e-06');ax[2].loglog(col(q,'T'),col(q,'recent_upper'),label=k)
    fmt(ax[2],Tlab,'recent-phase fraction bound');leg(ax[2]);ax[2].set_ylim(2e-6,1.1)
    finish(f,ax,'15_bath_gravity',['Selected free flyby, U = 1','Dense example, C','Unmixed population, κ = 10⁻⁶'])
    f,ax=panels(3,h=2.72);hist=table('history')
    for k in 'ABC':
        q=sel(hist,tag=k+'_main');x=col(q,'T');ax[0].loglog(x,pos(col(q,'Df')),label=k);ax[1].loglog(x,pos(col(q,'DE')),label=k)
    for a,yy in zip(ax[:2],[r'$D_f$',r'$D_{\mathcal{E}}$']):
        a.axhline(1e-3,ls=':',c='0.35',lw=1);fmt(a,Tlab,yy);a.set(xlim=(.1,100),ylim=(1e-10,17));leg(a)
    flux=table('flux_reconstruction')
    for t in [.01,.5,2.,100.]:
        q=sel(flux,tag='A_fine',T=str(t));r=col(q,'R');mu=col(q,'L');se=col(q,'se')
        line,=ax[2].plot(r,mu,label=f'T={t:g}')
        ax[2].fill_between(r,mu-2*se,mu+2*se,color=line.get_color(),alpha=.12)
    fmt(ax[2],Rlab,r'$L_{\varepsilon,*}$');leg(ax[2]);finish(f,ax,'16_relaxation',['Distribution convergence','Positive-binding convergence','Mechanical luminosity, A'])
def physical_figs():
    ph=table('physical_ages');proj=table('projected_profiles');f,ax=panels(3,h=2.72)
    systems=['Sun','cluster','IMBH','SgrA','dense'];labs=['Sun','Cluster','IMBH','Sgr A*','Dense']
    for j,k in enumerate(systems):
        q=sel(ph,system=k,cross='1');ax[0].loglog(col(q,'age_Gyr'),col(q,'Mb_Msun'),marker='o',ms=2.4,label=labs[j],ls='--' if k=='dense' else '-')
        pr=sel(proj,system=k)
        ax[1].loglog(col(pr,'R'),col(pr,'deflection_uas'),label=labs[j],ls='--' if k=='dense' else '-')
        ax[2].loglog(col(pr,'R'),col(pr,'M3D_Msun')/[1,1e5,1e4,4.3e6,1e5][j],label=labs[j],ls='--' if k=='dense' else '-')
    fmt(ax[0],'age (Gyr)',r'$M_b\ (M_\odot)$');fmt(ax[1],r'$\xi/r_h$',r'$\hat\alpha_b\ (\mu{\rm as})$')
    fmt(ax[2],Rlab,r'$a_b/a_M$');leg(ax[0]);finish(f,ax,'17_physical',['Mass, σ/m = 1 cm²/g','Projected bend, age 10 Gyr','Enclosed force, age 10 Gyr'])
    f,ax=panels(2,h=2.7)
    for cross,sty in [('0.1',':'),('1','-'),('10','--')]:
        q=sel(ph,system='cluster',cross=cross);ax[0].loglog(col(q,'age_Gyr'),col(q,'suppression_vs_Case0'),'o',ms=3,ls=sty,label=cross+' cm²/g')
    fmt(ax[0],'age (Gyr)',r'$M_b/M_b^{(0)}$');leg(ax[0])
    pp=table('physical_profiles')
    for t in ['0.01','0.1','1','10']:
        q=sel(pp,system='IMBH',cross='1',age_Gyr=t);ax[1].loglog(col(q,'r_pc'),col(q,'rho_b_GeV_cm3'),label=t+' Gyr')
    fmt(ax[1],r'$r\ ({\rm pc})$',r'$\rho_b\ ({\rm GeV}\,c^{-2}\,{\rm cm}^{-3})$');leg(ax[1],ncol=2)
    finish(f,ax,'18_ages',['Loss relative to the same seed, cluster','Finite-age profiles, IMBH'])
def boundaries():
    f,ax=panels()
    raw=table('critical_radius')
    for k in 'ABC':
        v=sel(raw,model=k);ax[0].semilogx(col(v,'T'),col(v,'R_true'),label=k)
    v=sel(raw,model='C');ax[0].semilogx(col(v,'T'),col(v,'R_meanE'),'--',c='black',lw=.9,label='C: mean x = 1')
    ax[0].axhline(.4,c='0.35',ls=':',lw=.8);fmt(ax[0],Tlab,r'$R_{crit}$');leg(ax[0],ncol=2)
    d=D;rt=d['rates']
    for j,label in [(1,'ejection'),(3,'self-capture'),(4,'evaporation')]:
        for n,sty,suf in [(22,'-','D'),(23,'--','W')]:
            ax[1].loglog(T[1:],rt[1:,j,n],c=C[j],ls=sty,label=label+' '+suf)
    fmt(ax[1],Tlab,'incoming bound participations');leg(ax[1],ncol=2);ax[1].set_ylim(.003,25)
    finish(f,ax,'19_critical',['Zero of the local mixed number source','Deep / weak incident pools, C'])
if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    validation();phase_figs();budget();radial_fig();validity_figs();physical_figs();boundaries()

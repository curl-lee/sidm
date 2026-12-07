from pathlib import Path
import os
from sidm.paths import run_root
ROOT = run_root("occupation")
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'qa'/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.colors import LogNorm,ListedColormap,BoundaryNorm
import numpy as np
from scipy.integrate import quad
from .occupation import *
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':8,'lines.linewidth':1.6,'axes.grid':False,'savefig.dpi':180,'pdf.fonttype':42})
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
colors=['#215d91','#b44932','#198065','#8b5c9e']; styles=['-','--','-.',':']
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)
def read(name):return np.genfromtxt(ROOT/'results'/(name+'.csv'),delimiter=',',names=True)

# 1: effective potential, true ellipse and radial source interval.
a=.7;e=.7;eps=-1/(2*a);j=np.sqrt(a*(1-e*e));rp=a*(1-e);ra=a*(1+e)
fig,axs=plt.subplots(1,2,figsize=(9.3,3.5),layout='constrained')
r=np.linspace(.07,1.65,900);ax=axs[0]
ax.plot(r,-1/r+j*j/(2*r*r),label=r'$\Phi_{\rm eff}$');ax.axhline(eps,color=colors[1],ls='--',label=r'$\varepsilon$')
ax.plot([rp,ra],[eps,eps],'ko');ax.annotate(r'$r_p$',(rp,eps),xytext=(rp+.04,eps+.7));ax.annotate(r'$r_a$',(ra,eps),xytext=(ra+.03,eps+.35))
ax.axvspan(.1,1,color='gray',alpha=.1);ax.set(xlim=(.07,1.65),ylim=(-1.6,3),xlabel=r'$r/L$',ylabel=r'$\Phi_{\rm eff}/(\mu/L)$',title='(a) Radial turning points');ax.legend()
E=np.linspace(0,TWOPI,700);x=a*(np.cos(E)-e);y=a*np.sqrt(1-e*e)*np.sin(E);ax=axs[1]
for rad,ls in [(.1,'--'),(1,':')]:ax.add_patch(plt.Circle((0,0),rad,fill=False,ls=ls,color='gray'))
ax.plot(x,y,color=colors[0]);ax.plot(0,0,'k*',ms=10);ax.plot([rp,-ra],[0,0],'ko',ms=4)
ax.set(xlabel=r'$X/L$',ylabel=r'$Y/L$',title='(b) A Kepler ellipse');ax.set_aspect('equal');ax.text(.12,.12,r'$R$');ax.text(.72,.72,r'$L$')
save(fig,'fig01_effective_potential')

Ee=np.geomspace(.055,12,501);je=np.linspace(0,3.2,421);Ec=np.sqrt(Ee[:-1]*Ee[1:]);jc=(je[:-1]+je[1:])/2
EE,JJ=np.meshgrid(Ec,jc);valid=JJ<=1/np.sqrt(2*EE);D=duty(-EE,JJ);g=density_of_states(-EE,JJ);S=g*D

def boundaries(ax,legend=True):
    es=np.geomspace(.055,12,900)
    ax.plot(es,1/np.sqrt(2*es),color='black',lw=1.1,label=r'$j_c(\varepsilon)$')
    for b,lab,ls,col in [(.1,'R','--','#cc3d2c'),(1.,'L',':','#ffffff')]:
        ev=np.geomspace(.055,1/b,700);jb=np.sqrt(np.maximum(0,2*b*(1-ev*b)))
        ax.plot(ev,jb,color=col,ls=ls,lw=1.3,label=rf'$r_p={lab}$ or $r_a={lab}$')
    ax.set(xscale='log',xlim=(.055,12),ylim=(0,3.2),xlabel=r'$\mathcal{E}=-\varepsilon L/\mu$',ylabel=r'$j/\sqrt{\mu L}$')
    if legend:ax.legend(loc='upper right',framealpha=.9,facecolor='#ddd')

# 2: allowed, intersecting and fully covered orbits.
fig,ax=plt.subplots(figsize=(8,3.9),layout='constrained')
state=np.where(valid,1,0);state=np.where(valid&(D>0),2,state);state=np.where(valid&(D>1-1e-12),3,state)
cmap=ListedColormap(['white','#e0e3e8','#81accc','#1b6c69'])
mesh=ax.pcolormesh(Ee,je,state,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),rasterized=True)
boundaries(ax);cb=fig.colorbar(mesh,ax=ax,ticks=[0,1,2,3]);cb.ax.set_yticklabels(['Forbidden','No source','Partial orbit','Full orbit'])
ax.set_title(r'Kepler orbit domain and source support: $R/L=0.1$')
save(fig,'fig02_allowed_region')

# 3: whole-orbit density of states.
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
mesh=ax.pcolormesh(Ee,je,np.where(valid,g,np.nan),norm=LogNorm(vmin=.1,vmax=3e4),cmap='viridis',rasterized=True)
boundaries(ax);fig.colorbar(mesh,ax=ax,label=r'$g/L^2$');ax.set_title('Whole-orbit phase-space density of states')
save(fig,'fig03_density_of_states')

# 4: same coordinates, distinct physical densities.
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,arr,norm,cbar,title in [(axs[0],np.where(valid&(S>0),S,np.nan),LogNorm(.1,400),r'$\mathcal{J}/(Q_0 L^2)$','(a) Orbit injection spectrum'),(axs[1],np.where(valid,D,np.nan),None,r'$\overline{f}_b/(Q_0t)=D$','(b) Orbit-averaged occupation')]:
    mesh=ax.pcolormesh(Ee,je,arr,cmap='viridis',norm=norm,rasterized=True,**({'vmin':0,'vmax':1} if norm is None else {}));boundaries(ax,False);ax.set_title(title);fig.colorbar(mesh,ax=ax,label=cbar)
save(fig,'fig04_injection_and_occupation')

# 5: orbit classes at fixed energy / circularity.
fig,axs=plt.subplots(2,2,figsize=(9.4,6.3),layout='constrained');lam=np.linspace(.0001,.99999,700)
for i,E in enumerate([.15,.7,2.,7.]):
    j=lam/np.sqrt(2*E);dd=duty(-E,j)
    axs[0,0].plot(lam,dd,styles[i],c=colors[i],label=rf'$\mathcal{{E}}={E:g}$')
    axs[0,1].plot(lam,lam*dd,styles[i],c=colors[i])
for i,l in enumerate([.05,.3,.7,.95]):
    E=np.geomspace(.01,11,1000);j=l/np.sqrt(2*E)
    axs[1,0].semilogx(E,duty(-E,j),styles[i],c=colors[i],label=rf'$j/j_c={l:g}$')
E=.7;e=np.linspace(.0001,.99999,700);j=np.sqrt((1-e*e)/(2*E));p=e*duty(-E,j);p/=np.trapezoid(p,e)
axs[1,1].plot(e,p,label=r'Finite source, $\mathcal{E}=0.7$');axs[1,1].plot(e,2*e,'--',color='gray',label=r'Complete-source limit: $2e$')
for ax in axs.ravel():ax.set_ylim(bottom=0)
axs[0,0].set(xlabel=r'$j/j_c$',ylabel=r'$D$',title='(a) Occupation at fixed energy');axs[0,0].legend(ncol=2)
axs[0,1].set(xlabel=r'$j/j_c$',ylabel=r'$\mathcal{J}/(8\pi^2Q_0 j_cT_r)$',title='(b) Injection at fixed energy')
axs[1,0].set(xlabel=r'$\mathcal{E}$',ylabel=r'$D$',title='(c) Occupation at fixed circularity');axs[1,0].legend(ncol=2)
axs[1,1].set(xlabel=r'$e$',ylabel=r'$p(e\mid\varepsilon)$',title='(d) Measure matters');axs[1,1].legend()
save(fig,'fig05_orbit_comparisons')

# 6: source residence fraction as actual mean-anomaly time measure.
fig,axs=plt.subplots(2,2,figsize=(9.3,5.8),layout='constrained');theta=np.linspace(0,TWOPI,1600)
for ax,(a,e,label) in zip(axs.ravel(),[(.3,.3,'Full orbit'),(.15,.6,'Crossing R'),(.7,.9,'Crossing R and L'),(2.,.2,'No intersection')]):
    eps=-1/(2*a);j=np.sqrt(a*(1-e*e));rr=radius_at_phase(theta,eps,j);dd=float(duty(eps,j))
    ax.axhspan(.1,1,color='#d9e7e7');ax.plot(theta/TWOPI,rr,color=colors[0]);ax.axhline(.1,color='gray',ls='--');ax.axhline(1,color='gray',ls=':')
    ax.set(xlabel=r'$\theta_r/(2\pi)=t_{\rm orb}/T_r$',ylabel=r'$r/L$',title=f'{label}:  D={dd:.4f}',xlim=(0,1),ylim=(0,max(1.15,rr.max()*1.1)))
save(fig,'fig06_residence_fraction')

# 7: exact finite time. Integer periods are deliberately distinguished.
a=.7;e=.9;eps=-1/(2*a);j=np.sqrt(a*(1-e*e));T=period(eps);dd=float(duty(eps,j));theta=np.linspace(0,TWOPI,1500)
fig,axs=plt.subplots(2,2,figsize=(9.2,5.7),layout='constrained')
for ax,tau in zip(axs.ravel(),[.1,1,10,100]):
    ax.plot(theta/TWOPI,finite_f(theta,tau*T,eps,j)/(tau*T),label=rf'$t/T_r={tau:g}$')
    if tau>=1:
        tt=tau+.37;ax.plot(theta/TWOPI,finite_f(theta,tt*T,eps,j)/(tt*T),'--',color=colors[1],label=rf'$t/T_r={tt:g}$')
    ax.axhline(dd,color='black',ls=':',label=r'$D$');ax.set(xlabel=r'$\theta_r/(2\pi)$',ylabel=r'$f_b/(Q_0t)$',xlim=(0,1));ax.legend()
save(fig,'fig07_finite_time')

# 8: independent numerical checks, errors shown honestly including roundoff.
fig,axs=plt.subplots(2,2,figsize=(9.5,6.1),layout='constrained');gain=read('gain')
for i,a in enumerate([.3,1.,3.,10.]):
    ns=np.unique(gain['order']);err=[max(abs(gain['relative_error'][(gain['vesc']==a)&(gain['order']==n)])) for n in ns]
    axs[0,0].loglog(ns,np.maximum(err,1e-15),styles[i],marker='o',c=colors[i],label=rf'$v_{{esc}}/s={a:g}$')
axs[0,0].set(xlabel='Angular quadrature order',ylabel=r'Max. $|Q_{\rm num}/Q_0-1|$',title='(a) Reverse collision gain');axs[0,0].legend(ncol=2)
axs[0,0].set_xticks([24,48,96,192,384],labels=['24','48','96','192','384'])
axs[0,0].xaxis.set_minor_locator(NullLocator())
rad=read('radial_quadrature');ode=read('orbit_ode')
axs[0,1].semilogy(np.arange(1,len(rad)+1),np.maximum(abs(rad['g_rel']),1e-16),'o',label=r'$g$: relative error')
axs[0,1].semilogy(np.arange(1,len(rad)+1),np.maximum(abs(rad['D_abs']),1e-16),'x',label=r'$D$: absolute error')
axs[0,1].set(xlabel='Orbit index',ylabel='Error',title='(b) Direct radial quadrature');axs[0,1].legend()
mc=read('dos_monte_carlo');idx=np.arange(1,len(mc)+1)
axs[1,0].errorbar(idx,mc['volume_MC']/mc['volume_exact']-1,yerr=2.201*mc['standard_error']/mc['volume_exact'],fmt='o',ms=4,capsize=3);axs[1,0].axhline(0,color='k',lw=.8)
axs[1,0].set(xlabel='Phase-space bin index',ylabel='MC / analytic - 1',title='(c) Six-dimensional volume, 95% intervals')
ft=read('finite_time')
for i,tau in enumerate([.1,1.,10.,100.]):
    d=ft[ft['t_over_T']==tau];axs[1,1].loglog(d['n_time'],d['max_abs_error'],styles[i],marker='o',c=colors[i],label=rf'$t/T_r={tau:g}$')
axs[1,1].set(xlabel='Backward-time samples',ylabel=r'Max. error in $f_b/(Q_0t)$',title='(d) Direct time quadrature');axs[1,1].legend(ncol=2)
axs[1,1].set_xticks([4096,16384,65536],labels=['4096','16384','65536'])
axs[1,1].xaxis.set_minor_locator(NullLocator())
save(fig,'fig08_verification')

# 9: weak binding at fixed j and finite energy marginal.
fig,axs=plt.subplots(1,3,figsize=(10.4,3.3),layout='constrained');E=np.geomspace(1e-5,.08,350);j=.5
S=source_spectrum(-E,j);D=duty(-E,j);limit=16*np.pi**2*j*parabolic_time(j)
axs[0].semilogx(E,S/limit);axs[0].axhline(1,color='gray',ls='--');axs[0].set(xlabel=r'$\mathcal{E}$',ylabel=r'$\mathcal{J}/\mathcal{J}_{0^-}$',title=r'(a) Fixed $j/\sqrt{\mu L}=0.5$')
axs[1].loglog(E,D,label=r'$D$');axs[1].loglog(E,D[0]*(E/E[0])**1.5,'--',color='gray',label=r'$\propto\mathcal{E}^{3/2}$');axs[1].set(xlabel=r'$\mathcal{E}$',ylabel=r'$\overline{f}_b/(Q_0t)$',title='(b) Long-period dilution');axs[1].legend()
Ee=np.geomspace(1e-5,9.99,300)
def marginal(E):
    upper=min(1.,1/E)
    if upper<=.1:return 0.
    return 16*np.pi**2*quad(lambda r:r*r*np.sqrt(2*(1/r-E)),.1,upper)[0]
m=np.array([marginal(x) for x in Ee]);m0=32*np.pi**2/5*np.sqrt(2)*(1-.1**2.5)
axs[2].semilogx(Ee,m/m0);axs[2].axhline(1,color='gray',ls='--');axs[2].set(xlabel=r'$\mathcal{E}$',ylabel=r'$(d\dot N/d\varepsilon)/(d\dot N/d\varepsilon)_{0^-}$',title='(c) Finite energy marginal')
save(fig,'fig09_weak_binding')

# 10: spatial source versus orbit selection; no implicit loss cone.
fig,axs=plt.subplots(1,2,figsize=(9.6,3.8),layout='constrained')
E=np.linspace(.05,10,700);jj=np.linspace(0,1.5,500);XX,YY=np.meshgrid(E,jj);aa,ee,rp,ra=elements(-XX,YY)
valid=YY<=1/np.sqrt(2*XX);D=duty(-XX,YY)
for ax,mask,title in [(axs[0],ra<=1,r'(a) Exact selection: $r_a\leq L$'),(axs[1],XX>=1,r'(b) Sufficient selection: $\varepsilon\leq-\mu/L$')]:
    val=np.where(valid,D*mask,np.nan);mesh=ax.pcolormesh(E,jj,val,shading='auto',vmin=0,vmax=1,cmap='viridis',rasterized=True)
    ax.plot(E,1/np.sqrt(2*E),'k-',lw=.8);ax.set(xscale='log',xlim=(.3,10),ylim=(0,1.5),xlabel=r'$\mathcal{E}=-\varepsilon L/\mu$',ylabel=r'$j/\sqrt{\mu L}$',title=title);fig.colorbar(mesh,ax=ax,label=r'$D\,\chi_h$')
    ax.set_xticks([.5,1,2,5,10],labels=['0.5','1','2','5','10'])
    ax.xaxis.set_minor_locator(NullLocator())
save(fig,'fig10_orbit_selection')
print('Created 10 PDF figures and PNG previews.')

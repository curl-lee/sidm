"""All publication figures, vector PDF plus PNG previews."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.integrate import solve_ivp
from .capture_analytic import *
from .phase_space import global_source
from sidm.paths import run_root
ROOT = run_root("microscopic"); F=ROOT/'figures'; D=ROOT/'results'
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':11,'legend.fontsize':8.5,
 'mathtext.fontset':'stix','figure.dpi':160,'savefig.dpi':180,'axes.spines.top':False,
 'axes.spines.right':False,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42})
C=['#163a5f','#b75428','#387d65','#86518c']
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
def table(file):
 return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(open(D/file))]
# 1: actual Kepler integrations, plus velocity-space construction.
f,ax=plt.subplots(1,2,figsize=(10,4))
def rhs(t,z):
 r=z[:2];return np.r_[z[2:],-r/np.linalg.norm(r)**3]
v1=np.array([-1.6,.4]);v2=np.array([-.4,1.6]);V=(v1+v2)/2;q=np.linalg.norm((v1-v2)/2);n=V/np.linalg.norm(V)
for v,end,label,style,col in [(v1,-3,'unbound 1 (in)','--',C[0]),(v2,-3,'unbound 2 (in)',':',C[1]),(V-q*n,4,'bound (out)','-',C[2]),(V+q*n,3,'unbound (out)','-.',C[3])]:
 sol=solve_ivp(rhs,[0,end],np.r_[1.,0.,v],rtol=1e-10,atol=1e-12,dense_output=True)
 tr=sol.sol(np.linspace(0,end,1300));ax[0].plot(tr[0],tr[1],style,c=col,lw=1.6,label=label)
 # Arrow goes toward collision for incoming and away for outgoing.
 a,b=(70,40) if end<0 else (50,80)
 ax[0].annotate('',xy=tr[:2,b],xytext=tr[:2,a],arrowprops=dict(arrowstyle='->',color=col))
ax[0].scatter([0,1],[0,0],c=['k',C[1]],s=[40,30],zorder=5)
ax[0].annotate('$M$',(0,0),xytext=(-.35,-.25));ax[0].annotate('scatter',(1,0),xytext=(1.2,.15))
ax[0].set(xlim=(-2,4),ylim=(-2,3),xlabel='$X/r_0$',ylabel='$Y/r_0$',title='(a) Computed Kepler trajectories')
ax[0].set_aspect('equal');ax[0].legend(loc='upper left',frameon=False)
angle=np.linspace(0,2*np.pi,300)
ax[1].plot(np.sqrt(2)*np.cos(angle),np.sqrt(2)*np.sin(angle),'k--',label='$v_{esc}$ boundary')
ax[1].plot(V[0]+q*np.cos(angle),V[1]+q*np.sin(angle),c=C[0],label='allowed $\\mathbf{v}_1^\\prime$')
for v,l,col in [(v1,'$\\mathbf{v}_1$',C[0]),(v2,'$\\mathbf{v}_2$',C[1]),(V-q*n,'$\\mathbf{v}_b$',C[2]),(V+q*n,'$\\mathbf{v}_u$',C[3])]:
 ax[1].annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=col,lw=1.4));ax[1].text(v[0]-.15,v[1]+.12,l,color=col)
ax[1].plot(*V,'ko',ms=3);ax[1].text(V[0]+.1,V[1],'$\\mathbf{V}$')
ax[1].set(xlabel='$v_X/\\sqrt{GM/r_0}$',ylabel='$v_Y/\\sqrt{GM/r_0}$',title='(b) Velocity-space construction');ax[1].set_aspect('equal');ax[1].legend(frameon=False,loc='lower left')
f.tight_layout();save(f,'fig01_kinematics')
# 2
f,ax=plt.subplots(figsize=(6.4,3.7));r=np.geomspace(.01,100,400)
for M,style in zip([.1,1,10],[':','-','--']):
 ax.loglog(r,density_ratio(np.sqrt(2*G*MSUN*M/(r*AU))/1.5e7),style,label=f'$M={M:g}M_\\odot$')
ax.set(xlabel='$r$ [AU]',ylabel='$n(r)/n_\\infty$',title='$s=150$ km s$^{-1}$; transparent source');ax.legend(frameon=False);f.tight_layout();save(f,'fig02_focusing')
# 3 probability with incoming feasibility.
f,ax=plt.subplots(1,2,figsize=(9,3.7));v=np.linspace(.001,2,500);VV,QQ=np.meshgrid(v,v)
P=probability(VV,QQ,1);P=np.ma.masked_where(VV*VV+QQ*QQ<1,P)
im=ax[0].pcolormesh(v,v,P,shading='auto',vmin=0,vmax=1,cmap='viridis',rasterized=True)
ax[0].plot(np.cos(np.linspace(0,np.pi/2)),np.sin(np.linspace(0,np.pi/2)),'k--',lw=1)
ax[0].set(xlabel='$V/v_{esc}$',ylabel='$q/v_{esc}$',title='(a) Two unbound inputs possible');f.colorbar(im,ax=ax[0],label='$P_{cap}$')
for q0,ls in zip([.6,1,1.5],['-',':','--']):
 pr=probability(v,q0,1);pr[v*v+q0*q0<1]=np.nan;ax[1].plot(v,pr,ls,label=f'$q/v_{{esc}}={q0}$')
ax[1].set(xlabel='$V/v_{esc}$',ylabel='$P_{cap}$',ylim=(-.02,1.02),title='(b) Conditional scattering probability');ax[1].legend(frameon=False);f.tight_layout();save(f,'fig03_probability')
# 4 physical rates.
f,ax=plt.subplots(1,2,figsize=(9,3.7));r=np.geomspace(RSUN,10*AU,400);S=local_mass(r)
ax[0].loglog(r/AU,S,c=C[0]);ax[1].loglog(r/AU,4*np.pi*r*r*S*AU,c=C[1])
ax[0].set(xlabel='$r$ [AU]',ylabel='$\\mathcal{S}_{cap}$ [g cm$^{-3}$ s$^{-1}$]',title='(a) Local source: $r^{-3/2}$')
ax[1].set(xlabel='$r$ [AU]',ylabel='$d\\dot M/dr$ [g s$^{-1}$ AU$^{-1}$]',title='(b) Shell source: $r^{1/2}$')
f.tight_layout();save(f,'fig04_local_shell')
# 5 finite-cell densities avoid plotting an infinite endpoint.
h=np.load(D/'phase_histograms.npz'); xe=np.linspace(-1,0,121);ye=np.linspace(0,1,121)
pr=joint_cell_prob(xe[:-1,None],xe[1:,None],ye[None,:-1],ye[None,1:])/np.diff(xe)[:,None]/np.diff(ye)[None,:]
f,ax=plt.subplots(1,2,figsize=(9.6,4));im=ax[0].pcolormesh(xe,ye,np.ma.masked_where(pr.T<=0,pr.T),cmap='viridis',shading='flat',rasterized=True,norm=LogNorm(.04,40))
x=np.linspace(-.999,-.001,600)
ax[0].plot(x,np.sqrt(1+x),'k-',lw=1,label='$v_r=0$ at fixed $r$')
ax[0].plot(x,1/(2*np.sqrt(-x)),'k--',lw=1,label='global circular limit')
ax[0].axhline(0,color='k',lw=1);ax[0].set(ylim=(0,1.1),xlabel='$x=\\varepsilon/(GM/r)$',ylabel='$y=j/(rv_{esc})$',title='(a) Theory, finite-cell averages');ax[0].legend(loc='upper left',frameon=False);f.colorbar(im,ax=ax[0],label='$p(x,y)$')
mc=h['hxy'].mean(axis=0)/(1/15)**2
im=ax[1].pcolormesh(h['x2'],h['y2'],np.ma.masked_where(mc.T<=0,mc.T),shading='flat',rasterized=True,cmap='viridis',norm=LogNorm(.04,40))
ax[1].plot(x,np.sqrt(1+x),'k-');ax[1].set(xlabel='$x$',ylabel='$y$',title='(b) Weighted collision Monte Carlo',ylim=(0,1.1));f.colorbar(im,ax=ax[1],label='$p(x,y)$')
f.tight_layout();save(f,'fig05_phase_joint')
# 6 marginals.
f,ax=plt.subplots(1,2,figsize=(9,3.7))
for axis,edges,arr,fn,lab in [(ax[0],h['xe'],h['hx'],px,'x'),(ax[1],h['ye'],h['hy'],py,'y')]:
 xx=np.linspace(edges[0],edges[-1],500);axis.plot(xx,fn(xx),c=C[0],label='analytic')
 axis.errorbar((edges[1:]+edges[:-1])/2,arr.mean(axis=0),yerr=arr.std(axis=0,ddof=1)/np.sqrt(len(arr)),fmt='o',ms=3,c=C[1],label='MC, $1\\sigma$')
 axis.set(xlabel='$'+lab+'$',ylabel='$p('+lab+')$');axis.legend(frameon=False)
f.tight_layout();save(f,'fig06_marginals')
# 7 normalized global physical spectrum in dimensionless coordinates.
f,ax=plt.subplots(figsize=(7,4.2));ee=np.geomspace(.003,20,240); jj=np.linspace(0,1.42,220)
E,J=np.meshgrid(np.sqrt(ee[:-1]*ee[1:]),(jj[:-1]+jj[1:])/2)
tot=16*np.pi**2/3*2**1.5*2/3*(1-.05**1.5);spec=global_source(-E,J,.05,1)/tot
im=ax.pcolormesh(ee,jj,np.ma.masked_where(spec<=0,spec),shading='flat',rasterized=True,cmap='viridis',norm=LogNorm(1e-4,5))
ax.set(xscale='log',xlabel='$-\\varepsilon/(GM/R_{max})$',ylabel='$j/\\sqrt{GMR_{max}}$',title='$R/R_{max}=0.05$; source radius restricted, orbits unrestricted')
f.colorbar(im,ax=ax,label='normalized mass injection density');f.tight_layout();save(f,'fig07_global_spectrum')
# 8 parameters individually varied; source cut fixed unless stated.
f,ax=plt.subplots(2,3,figsize=(10,5.8));factor=np.geomspace(.1,10,200)
for a,(name,powr) in zip(ax.flat,[('$M/M_0$',1.5),('$\\rho_\\infty/\\rho_0$',2),('$s/s_0$',-2),('$(\\sigma/m_\\chi)/(\\sigma/m_\\chi)_0$',1),('$R_{max}/R_{max,0}$',1.5)]):
 val=factor**powr
 if 'R_{max}' in name: val=(factor**1.5-(RSUN/AU)**1.5)/(1-(RSUN/AU)**1.5)
 a.loglog(factor,val,c=C[0]);a.set(xlabel=name,ylabel='$\\dot M/\\dot M_0$');a.text(.08,.85,f'slope {powr:+g}',transform=a.transAxes)
ax.flat[-1].axis('off');ax.flat[-1].text(.04,.8,'Reference (illustrative)\n$M_0=M_\\odot$\n$\\rho_0=0.4$ GeV $c^{-2}$ cm$^{-3}$\n$s_0=150$ km s$^{-1}$\n$(\\sigma/m)_0=1$ cm$^2$ g$^{-1}$\n$R_{max,0}=1$ AU',va='top',linespacing=1.6)
f.tight_layout();save(f,'fig08_scaling')
# 9 numeric validation.
qr=table('angular_convergence.csv');mr=table('monte_carlo.csv');f,ax=plt.subplots(1,2,figsize=(9,3.7))
for n,style in zip([40,80,160,640],['o-','s--','^:','d-.']):
 ax[0].loglog([q['a'] for q in qr],[max(abs(q[f'angle_{n}']/q['analytic']-1),1e-15) for q in qr],style,ms=4,label=f'$N_\\alpha={n}$')
ax[0].set(xlabel='$v_{esc}/s$',ylabel='absolute relative error',title='(a) Incoming-speed quadrature');ax[0].legend(frameon=False)
ax[1].errorbar([q['a'] for q in mr],[100*q['relative_error'] for q in mr],yerr=[100*q['ci95_half']/q['analytic'] for q in mr],fmt='o',color=C[1],capsize=3)
ax[1].axhline(0,c='k',lw=1);ax[1].set(xscale='log',xlabel='$v_{esc}/s$',ylabel='relative deviation [%]',title='(b) Collision MC, 95% intervals')
f.tight_layout();save(f,'fig09_verification')
# 10 finite region.
f,ax=plt.subplots(1,2,figsize=(9,3.7));z=np.linspace(0,1,500)
ax[0].plot(z,(1-z)**1.5,'--',label='sufficient energy cut');ax[0].plot(z,np.sqrt(1-z)/(1+z),'-',label='exact apocenter cut')
ax[0].set(xlabel='$r/R_h$',ylabel='accepted local source / $\\mathcal{C}_{cap}$');ax[0].legend(frameon=False)
eta=np.geomspace(1e-4,.95,150);rat=np.array([finite_integrals(e)[1]/finite_integrals(e)[0] for e in eta])
ax[1].semilogx(eta,rat,c=C[1]);ax[1].axhline(24-16*np.sqrt(2),ls='--',c='k',label='$24-16\\sqrt{2}$');ax[1].set(xlabel='$R/R_h$',ylabel='$\\dot M_{apo}/\\dot M_E$');ax[1].legend(frameon=False);f.tight_layout();save(f,'fig10_finite_region')
print('Wrote 10 PDF figures and PNG previews.')

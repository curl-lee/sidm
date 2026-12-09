"""Publication figures. All distances, velocities and rates use the units in the report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from .common import (FIG,DATA,F0,PI,TAU,K,A0,load_rows,sample,scatter,direction,norm2,invariants)
from .validation import PAIRS
from .bu_scattering import rates,pair_params
from .bb_scattering import direct
from .collision_rates import focusing,local_times,orbit_bu,orbit_bb_slope

C=['#12645d','#a64a29','#454c94','#997000','#447896']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
        'axes.grid':True,'grid.alpha':.19,'grid.linewidth':.55,'lines.linewidth':1.85,
        'legend.fontsize':8,'legend.frameon':False,'savefig.dpi':180,'pdf.fonttype':42})
def panel():return plt.subplots(1,2,figsize=(7.35,2.72),layout='constrained')
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),metadata={'Creator':'SIDM collisional evolution','CreationDate':None})
    plt.close(fig)
def legend(ax,**kw):ax.legend(handlelength=1.8,**kw)
def pair_plot():
    fig,(a,b)=panel()
    yield_bu = np.linspace(-1, 1, 501)
    branches = [(np.maximum(yield_bu, 0), C[0], r'$bu\to bb$'),
                (1 - abs(yield_bu), C[2], r'$bu\to bu$'),
                (np.maximum(-yield_bu, 0), C[1], r'$bu\to uu$')]
    for probability, color, label in branches:
        a.plot(yield_bu, probability, color=color, label=label)
    a.set(xlabel=r'$-B=(E-U)/(2V_c q)$',ylabel='Outcome probability',ylim=(-.02,1.05));legend(a,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3)
    gamma=np.linspace(-1,1,601);y=1.
    for x,u,style in [(.8,.15,'-'),(.45,.45,'--'),(.3,1.3,'-.')]:
        v,w=np.sqrt(2*(y-x)),np.sqrt(2*(y+u))
        d=.25*np.sqrt((v*v+w*w)**2-(2*v*w*gamma)**2)
        net_yield=(x-u)/(2*d)
        b.plot(gamma,net_yield,style,label=rf'$x={x:g},\,U/s^2={u:g}$')
    b.axhline(0,c='0.6',lw=.6)
    b.set(xlabel=r'Opening-angle cosine $\hat v\cdot\hat w$',ylabel=r'$\langle\Delta N_b\rangle$',ylim=(-.95,.95));legend(b,loc='center',bbox_to_anchor=(.5,.625),fontsize=7,labelspacing=.23)
    save(fig,'01_bu_branches')
def rate_plots():
    data=[r for r in load_rows('local_forward') if r['case'].startswith('bu') and r['level']=='17']
    fig,(a,b)=panel();x=np.geomspace(.035,5.,450)
    cap,ex,ej,total,net=rates(x,x)
    for ax,i,c,label,curve in [(a,0,C[0],r'Self-capture',cap),(b,2,C[1],r'Ejection',ej)]:
        ax.loglog(x,curve,color=c,label=label)
        for r in data:
            if int(r['index'])!=i:continue
            xx,y=map(float,r['case'].split('_')[1:])
            ax.errorbar(xx,float(r['estimate']),yerr=2*float(r['se']),fmt='o' if y<=1 else 's',
                        color='black',mfc='white',ms=4,lw=.8,zorder=3)
        ax.set(xlabel=r'$x=E/s^2$',ylabel=r'$\tau_s\,\nu$',xlim=(.035,5.))
        legend(ax,loc='lower right' if i==0 else 'lower left')
    a.loglog(x[x<.36],K*x[x<.36]**2,':',color='0.5')
    b.axhline(2*K,ls=':',color='0.5',lw=1)
    save(fig,'02_bu_rates')
    fig,(a,b)=panel();x=np.linspace(.01,2.65,360)
    a.axhline(0,c='0.4',lw=.75);a.axvline(1,c='0.45',ls=':',lw=1)
    a.plot(x,2*K*(x-1),c=C[0],label='Exact rate')
    for r in data:
        if r['index']=='4':
            xx=float(r['case'].split('_')[1]);a.errorbar(xx,float(r['estimate']),yerr=2*float(r['se']),fmt='o',
                                                       color=C[1],ms=4,zorder=3)
    a.set(xlabel=r'$x=E/s^2$',ylabel=r'$\tau_s\,\gamma_{\rm net}$');legend(a)
    r=np.geomspace(.045,4,400)
    b.semilogx(r,np.maximum(1-r,0)**1.5,c=C[2],label=r'$E>s^2$')
    b.semilogx(r,1-np.maximum(1-r,0)**1.5,c=C[1],ls='--',label=r'$0<E<s^2$')
    b.axvline(1,c='0.45',ls=':',lw=1)
    b.set(xlabel=r'$r/r_h$',ylabel='Fraction of initial bound targets',ylim=(-.03,1.07));legend(b)
    save(fig,'03_energy_divide')
def post_bu():
    fig,(a,b)=panel();u=sample(411,0,17,2);axis=direction(2*u[:,0]-1,TAU*u[:,1])
    for i,(name,r,v,w) in enumerate(PAIRS):
        v=np.array(v);w=np.array(w)
        m,d,*_=pair_params(v,w,1/r);x=1/r-norm2(v)/2
        one,two,_=scatter(v,w,axis);en=[];js=[]
        for vel in (one,two):
            e,j=invariants(vel,r);en.extend(e[e>0]);js.extend(j[e>0])
        edges=np.linspace(0,2.05,49);edgesj=np.linspace(0,1.43,41)
        a.plot([max(0,m-d),max(0,m-d),m+d,m+d],[0,1/d,1/d,0],color=C[i],label=rf'$x={x:.4g}$')
        counts=np.histogram(en,edges)[0]/len(u)/np.diff(edges)
        sel=(edges[:-1]>max(0,m-d))&(edges[1:]<m+d)
        a.plot(((edges[1:]+edges[:-1])/2)[sel][::4],counts[sel][::4],'.',ms=4,color=C[i])
        b.stairs(np.histogram(js,edgesj)[0]/len(u)/np.diff(edgesj),edgesj,color=C[i])
    a.set(xlabel=r"$E'/s^2$",ylabel='Bound yield per unit energy',ylim=(0,None));legend(a)
    b.set(xlabel=r"$j'/(r_h s)$",ylabel='Bound yield per unit angular momentum')
    save(fig,'04_daughter_distribution')
def bb_figs():
    fig,(a,b)=panel()
    z=np.linspace(.005,.999,180); v,w=np.meshgrid(z,z);g=np.sqrt(v*v+w*w)
    # Perpendicular incoming vectors maximize d at fixed speeds.
    m=.5-.25*(v*v+w*w);d=g*g/4
    h=a.pcolormesh(v,w,np.maximum(0,1-m/d),shading='auto',cmap='viridis',vmin=0,vmax=1,rasterized=True)
    a.grid(False);a.plot(z,np.sqrt(1-z*z),'--',c='white',lw=1)
    a.set(xlabel=r'$v_1/v_{\rm esc}$',ylabel=r'$v_2/v_{\rm esc}$',aspect='equal')
    fig.colorbar(h,ax=a,label=r'$P_{\rm evap}$')
    with np.load(DATA/'bb_spectrum.npz') as dn:
        edges=dn['edges'];b.stairs(dn['density'],edges,color=C[0],label='Forward events')
    xx=np.linspace(0,1,180)
    b.plot(xx,3.5*(1-xx)**2.5,'--',color=C[1],label='Analytic')
    b.set(xlabel=r'$U_{\rm esc}/\Psi$',ylabel='Conditional probability density',ylim=(0,3.7));legend(b)
    save(fig,'05_bb_evaporation')
    fig,(a,b)=panel()
    raw,lo,hi=direct(sample(415,0,19,8));edges1=np.linspace(-1,1,72);edges2=np.linspace(0,1,65)
    dens=np.histogram2d(2*lo,2*hi,bins=(edges1,edges2),weights=raw[:,0])[0]
    dens/=raw[:,0].sum()*np.diff(edges1)[0]*np.diff(edges2)[0]
    h=a.pcolormesh(edges1,edges2,np.ma.masked_less_equal(dens.T,0),cmap='viridis',
                    norm=LogNorm(vmin=.03,vmax=8),rasterized=True)
    a.grid(False);a.axvline(0,color='white',ls='--',lw=1)
    a.set(xlabel=r"$\min(E'_1,E'_2)/\Psi$",ylabel=r"$\max(E'_1,E'_2)/\Psi$")
    fig.colorbar(h,ax=a,label='Event density')
    z=np.linspace(0,1,200)
    b.axhline(0,lw=.7,color='.45');b.plot(z,z*z/2-8*(1-z)**2/15,c=C[0])
    b.set(xlabel=r'$E/\Psi$',ylabel=r'$B_c[C,C]/(8\pi\sigma_\chi C^2\Psi^2)$')
    save(fig,'06_bb_redistribution')
def diagnostics():
    fig,(a,b)=panel();r=np.geomspace(.025,12,420);y=1/r
    for t,c in zip((.002,.01,.04,.1),C):
        value=A0*t*y**1.5/focusing(y);run=t*local_times(y)[2]<.3
        a.loglog(r[run],value[run],c=c,label=rf'$T={t:g}$')
        a.loglog(r[~run],value[~run],c=c,ls=':',lw=1.2)
    a.axhline(1,lw=.7,c='0.4')
    a.set(xlabel=r'$r/r_h$',ylabel=r'$n_b^{(0)}/n_u$');legend(a,ncol=2)
    te,tbb,nu,bb=local_times(y)
    b.loglog(r,te,c=C[0],label=r'$n_b^{(0)}=n_u$')
    b.loglog(r,tbb,c=C[1],ls='--',label='Equal target rates')
    b.loglog(r,1/nu,c=C[2],ls='-.',label='First mixed collision')
    b.set(xlabel=r'$r/r_h$',ylabel=r'$t/\tau_s$');legend(b)
    save(fig,'07_density_comparison')
    fig,(a,b)=panel();ar=np.geomspace(.014,8,380);e=.6
    a.loglog(ar,1/orbit_bu(ar),c=C[0],label=r'$\bar\nu_{bu}^{-1}$')
    a.loglog(ar,1/(.01*orbit_bb_slope(ar,e)),c=C[1],ls='--',label=r'$\bar\nu_{bb}^{-1},\,T=.01$')
    a.loglog(ar,TAU*.001*ar**1.5,c=C[2],ls='-.',label=r'$T_r,\,\kappa=.001$')
    a.axhline(np.sqrt(PI)/4,c='0.4',ls=':',label=r'Background at $\infty$')
    a.set(xlabel=r'$a/r_h$',ylabel=r'Time in $\tau_s$');legend(a)
    for e,c in zip((0.,.6,.95),C):
        b.loglog(ar,TAU*.001*ar**1.5*(orbit_bu(ar)+.01*orbit_bb_slope(ar,e)),
                 c=c,label=rf'$e={e:g}$')
    b.axhline(.1,c='0.4',ls=':',lw=1)
    b.set(xlabel=r'$a/r_h$',ylabel=r'$T_r(\bar\nu_{bu}+\bar\nu_{bb})$');legend(b)
    save(fig,'08_timescales')
def kernels():
    fig,axs=panel()
    for ax,tag,title in zip(axs,['kernel_bu_critical','kernel_bb'],[r'$bu$, critical orbit',r'$bb$, overlapping orbits']):
        with np.load(DATA/(tag+'.npz')) as dat:
            x,j,H=dat['energy_edges'],dat['j_edges'],dat['bin_integrals']
        density=H/(np.diff(x)[:,None]*np.diff(j)[None,:]);vmax=np.max(density)
        ax.grid(False);h=ax.pcolormesh(x,j,np.ma.masked_less_equal(density.T,0),
                     norm=LogNorm(vmin=vmax/1200,vmax=vmax),cmap='viridis',rasterized=True)
        xx=np.linspace(max(.08,x[0]),x[-1],240);ax.plot(xx,1/np.sqrt(2*xx),'--',lw=1.0,c='#6c3330')
        ax.set(xlim=(x[0],x[-1]),ylim=(j[0],j[-1]),xlabel=r"$E'/s^2$",ylabel=r"$j'/(r_hs)$",title=title)
        fig.colorbar(h,ax=ax)
    save(fig,'09_orbit_kernels')
def perturbation():
    fig,(a,b)=panel()
    data=load_rows('window_correction');xx=np.linspace(.1,2.5,140)
    a.plot(xx,2*K*(xx-1),'--',c='0.3',label='Full source')
    for e,c in zip((.20,.75),C):
        rr=[r for r in data if float(r['e'])==e]
        a.errorbar([float(r['x']) for r in rr],[float(r['finite_L']) for r in rr],yerr=[2*float(r['finite_se']) for r in rr],
                   fmt='o-',ms=3.5,lw=1.1,c=c,label=rf'Shell, $e={e:g}$')
    a.axhline(0,lw=.7,color='.5');a.set(xlabel=r'$E/s^2$',ylabel=r'$\tau_s\,\bar L[F_{\rm src}]$');legend(a)
    rr=np.geomspace(.05,4.,480)
    for t,c in zip((.002,.006,.015),C):
        frac=K*(.4/rr-1)*t
        ok=t*local_times(1/rr)[2]<.3
        b.semilogx(rr[ok],frac[ok]*100,c=c,label=rf'$T={t:g}$')
    b.axhline(0,lw=.7,color='.5');b.axvline(.4,lw=.8,ls=':',color='.45')
    b.set(xlabel=r'$r/r_h$',ylabel=r'$(n_b-n_b^{(0)})/n_b^{(0)}$ [%]');legend(b)
    save(fig,'10_initial_correction')
if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    pair_plot();rate_plots();post_bu();bb_figs();diagnostics();kernels();perturbation()

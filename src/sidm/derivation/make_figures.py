"""Draw the ten paper figures from the saved integrals and orbital solutions."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter
from scipy.integrate import solve_ivp
from .experiments import ROOT, OUT, CASES, MASS, AU, YR, units, emit
from .radial import PI, TAU, full_rate, radial_cdf, occupation, window_primitive, orbit_mass, total_rate, front

FIG=ROOT/'figures'
BLUE,ORANGE,GREEN,PURPLE,GRAY='#176b91','#b94e26','#197c65','#79578d','#58636e'
COLORS=[BLUE,ORANGE,GREEN,PURPLE]
STYLES=['-','--','-.',':']
AGES=(.1,1.,10.,100.)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9.5,
 'axes.labelsize':9.5,'axes.labelcolor':'#202c34','axes.edgecolor':'#475660',
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'lines.linewidth':1.55,
 'axes.titlelocation':'left','axes.titleweight':'bold','legend.fontsize':7.7,'legend.frameon':False,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.formatter.use_mathtext':True,
 'pdf.fonttype':42,'savefig.dpi':190,'mathtext.fontset':'dejavusans'})
def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def sel(rows,**kwargs):
    return [row for row in rows if all(str(row[k])==str(v) if isinstance(v,str)
                     else float(row[k])==v for k,v in kwargs.items())]
def col(rows,key):
    return np.asarray([float(row[key]) for row in rows])
def setup(n=2, height=3.25, rows=1):
    return plt.subplots(rows,n,figsize=(8.25,height),layout='constrained',squeeze=False)
def save(f,key):
    for ax in f.axes:
        for axis in (ax.xaxis,ax.yaxis):
            if axis.get_scale()=='log':axis.set_minor_formatter(NullFormatter())
    f.savefig(FIG/(key+'.pdf'),bbox_inches='tight',pad_inches=.055)
    plt.close(f)
def name(ax,s):
    ax.set_title(s,pad=6)
def step_profile(ax, group, fields, factor, color, style, label, min_radius=.013, max_radius=200):
    lo,hi=col(group,'lo'),col(group,'hi')
    y,err=col(group,fields[0]),col(group,fields[1])
    valid=(lo>=min_radius)&(hi<=max_radius)&(y>0)&(err<.14*y)
    x=np.sqrt(lo[valid]*hi[valid])
    ax.plot(x,y[valid]*factor,color=color,ls=style,label=label)
    return x,y[valid]*factor
def mechanism():
    f,grid=setup(height=3.42); a,b=grid[0]
    v1,v2=np.array([-1.6,.4]),np.array([-.4,1.6])
    vb,vu=np.array([-.4,.4]),np.array([-1.6,1.6])
    def rhs(t,y):
        return [y[2],y[3],*(-y[:2]/np.hypot(*y[:2])**3)]
    for v,end,c,ls,lab in [(v1,-2.6,BLUE,'--','incoming 1'),(v2,-2.6,PURPLE,':','incoming 2'),
                  (vb,TAU*(1/1.68)**1.5,GREEN,'-','captured'),(vu,2.5,ORANGE,'-.','escaping')]:
        tr=solve_ivp(rhs,(0,end),np.r_[1.,0.,v],method='DOP853',rtol=1e-10,atol=1e-12,dense_output=True).sol(np.linspace(0,end,601))
        a.plot(*tr[:2],color=c,ls=ls,label=lab)
        i,k=(120,97) if end<0 else (68,87)
        a.annotate('',xy=tr[:2,k],xytext=tr[:2,i],arrowprops=dict(arrowstyle='->',color=c,lw=1.35))
    a.scatter([0],[0],s=26,c='black',zorder=4);a.text(-.24,-.3,'$M$')
    a.scatter([1],[0],s=21,c=ORANGE,zorder=4);a.text(1.12,.13,'collision',fontsize=8)
    a.set(xlabel='$X/r_0$',ylabel='$Y/r_0$',xlim=(-1.2,3.6),ylim=(-2.1,2));a.set_aspect('equal')
    a.legend(loc='lower left',ncol=2,columnspacing=.75,handlelength=1.6)
    name(a,'(a)  Kepler trajectories')
    u=np.linspace(0,TAU,241);V=(v1+v2)/2;q=np.linalg.norm(v1-v2)/2
    b.plot(np.sqrt(2)*np.cos(u),np.sqrt(2)*np.sin(u),c=GRAY,ls='--',label='escape circle')
    b.plot(V[0]+q*np.cos(u),V[1]+q*np.sin(u),c='#9aa9af',label='outgoing locus')
    for v,c,lab,off in [(v1,BLUE,'1',(-.28,-.12)),(v2,PURPLE,'2',(.07,.03)),
                        (vb,GREEN,'b',(.03,.10)),(vu,ORANGE,'u',(-.22,.13))]:
        b.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=c,lw=1.6))
        b.text(v[0]+off[0],v[1]+off[1],f'$v_{lab}$',color=c)
    b.plot(*V,'k.',ms=5);b.text(V[0]+.09,V[1]+.03,'$V$',fontsize=8)
    b.set(xlabel=r'$v_X/\sqrt{GM/r_0}$',ylabel=r'$v_Y/\sqrt{GM/r_0}$',xlim=(-2.1,1.6),ylim=(-1.59,2.15))
    b.set_aspect('equal');b.legend(loc='lower left',fontsize=7.2);name(b,'(b)  Velocities at the collision')
    save(f,'01_capture')
def local():
    f,g=setup(height=2.95);a,b=g[0]
    ru=6.957e10/AU;rad=np.geomspace(ru,10,300)
    rate=full_rate(rad)*units('solar1')[0]
    for ax,y,lab,title in [(a,rate,r'$\mathcal{C}_{\rm cap}$ [cm$^{-3}$ s$^{-1}$]','(a)  Production per volume'),
              (b,4*PI*(rad*AU)**2*rate*AU,r'$\mathrm{d}\dot N/\mathrm{d}r$ [s$^{-1}$ AU$^{-1}$]','(b)  Production per radial interval')]:
        ax.loglog(rad,y,c=BLUE,label='$L=10$ AU')
        use=rad<=1;ax.loglog(rad[use],y[use],ls='--',lw=2.0,c=ORANGE,label='$L=1$ AU')
        ax.axvline(1,lw=.7,ls=':',c=GRAY);ax.set(xlabel='birth radius $r$ [AU]',ylabel=lab);name(ax,title);ax.legend()
    save(f,'02_birth')
def spacegrid():
    en=np.geomspace(.018,56,301);j=np.geomspace(.024,6.2,211);E,J=np.meshgrid(en,j)
    A=.5/E;valid=J*J<=A;ec=np.sqrt(np.maximum(0,1-J*J/A));p=J*J/(1+ec)
    F=occupation(A,p,.02,1);return en,j,E,J,A,F,valid
def orbital():
    f,g=setup(height=3.06);a,b=g[0]
    en,j,E,J,A,F,valid=spacegrid()
    a.fill_between(en,.022,1/np.sqrt(2*en),color='#d2e6ed',label='bound Kepler domain')
    a.plot(en,1/np.sqrt(2*en),c=BLUE,label='$j_c(E)$')
    for radius,c,style,l in [(1,ORANGE,'--','$r=L$'),(.02,GREEN,'-.','$r=R$')]:
        where=en<1/radius;a.plot(en[where],np.sqrt(2*radius*(1-en[where]*radius)),c=c,ls=style,label=l)
    s=8*PI**2*J*TAU*A**1.5*F
    np.savez_compressed(OUT/'injection_grid.npz',binding=en,angular_momentum=j,valid=valid,
                        duty=np.where(valid,F,np.nan),injection=np.where(valid,s,np.nan))
    im=b.pcolormesh(en,j,np.ma.masked_where(~valid|(s<=0),s),shading='auto',rasterized=True,cmap='viridis',norm=LogNorm(.01,350))
    b.plot(en,1/np.sqrt(2*en),lw=.85,color=GRAY);f.colorbar(im,ax=b,pad=.02,label='$S/(Q_0L^2)$',extend='both')
    for ax in (a,b):
        ax.set(xscale='log',yscale='log',xlim=(en[0],en[-1]),ylim=(.025,6),xlabel=r'$E/(\mu/L)$',ylabel=r'$j/\sqrt{\mu L}$')
    name(a,'(a)  Bound and locally accessible orbits');name(b,'(b)  Injection per energy and angular momentum');a.legend(loc='upper right')
    save(f,'03_orbits')
def residence():
    f,g=setup(height=3.08);a,b=g[0];x=np.linspace(0,TAU,800);data=read('residence')
    for e,c,st in zip((.25,.65,.9),COLORS,STYLES):
        a.plot(np.cos(x)-e,np.sqrt(1-e*e)*np.sin(x),c=c,ls=st,label=f'$e={e:g}$')
        group=sel(data,e=e);lo=col(group,'lo');hi=col(group,'hi')
        xo=np.linspace(1-e+2e-3*e,1+e-2e-3*e,400)
        b.semilogy(xo,xo/(PI*np.sqrt((xo-(1-e))*(1+e-xo))),c=c,ls=st)
        b.plot((lo+hi)/2,col(group,'numerical_probability')/(hi-lo),'o',c=c,ms=2.0,alpha=.85)
    a.plot(0,0,'k.',ms=8);a.set_aspect('equal');a.set(xlabel='$X/a$',ylabel='$Y/a$');a.legend(loc='upper left',fontsize=7)
    b.set(xlabel='$r/a$',ylabel='$a\\,p_r$ [dimensionless]',ylim=(.045,24));name(a,'(a)  Fixed semimajor axis');name(b,'(b)  Time spent in a radial shell')
    save(f,'04_residence')
def duties():
    f,g=setup(height=3.05);a,b=g[0];en,j,E,J,A,F,valid=spacegrid()
    im=a.pcolormesh(en,j,np.ma.masked_where(~valid,F),cmap='cividis',vmin=0,vmax=1,rasterized=True,shading='auto')
    a.plot(en,1/np.sqrt(2*en),color=GRAY,lw=.8);f.colorbar(im,ax=a,pad=.02,label='$F_{\\rm src}$')
    a.set(xscale='log',yscale='log',xlim=(en[0],en[-1]),ylim=(.025,6),xlabel=r'$E/(\mu/L)$',ylabel=r'$j/\sqrt{\mu L}$')
    aa=np.geomspace(.008,50,310)
    for e,c,st in zip((0,.5,.9),COLORS,STYLES):
        b.semilogx(aa,occupation(aa,aa*(1-e),.02,1),ls=st,c=c,label=f'$e={e:g}$')
    b.set(xlabel='$a/L$',ylabel=r'$\overline{f}_b/(Q_0t)$',ylim=(-.045,1.07));b.legend(loc='upper right')
    name(a,'(a)  Orbital time fraction in the source');name(b,'(b)  Occupation along fixed eccentricity')
    save(f,'05_duty')
def growth():
    data=read('profiles')
    f=plt.figure(figsize=(8.25,5.0),layout='constrained')
    grid=f.add_gridspec(2,2,height_ratios=(1.4,.75))
    a,b=f.add_subplot(grid[0,0]),f.add_subplot(grid[0,1])
    ratio_ax=f.add_subplot(grid[1,:])
    d=sel(data,model='shell');x=col(d,'r')
    a.loglog(x,full_rate(x)/full_rate(1),c=GRAY,ls=':',label='full source')
    for m,c,ls,lab in [('shell',BLUE,'-','shell, all apoapses'),('halo2',ORANGE,'--','$r_a\\leq 2L$'),('halo1',GREEN,'-.','$r_a\\leq L$')]:
        d=sel(data,model=m);x=col(d,'r');y=col(d,'rate')/full_rate(1);use=y>0
        a.loglog(x[use],y[use],c=c,ls=ls,label=lab)
    early=sel(read('finite_shells'),model='shell',kind='cohort',t_over_TL=.1)
    lo,hi=col(early,'lo'),col(early,'hi');v=col(early,'density_rate');se=col(early,'density_rate_se')
    use=(lo>.009)&(hi<2)&(v>0)&(se<.12*v)
    a.plot(np.sqrt(lo[use]*hi[use])[::2],v[use][::2]/full_rate(1),'o',mfc='white',mec=PURPLE,
           ms=3,linewidth=0,label=r'instantaneous, $0.1T_L$')
    for m,c,ls,lab in [('short',ORANGE,'--','$L/L_0=0.3$'),('shell',BLUE,'-','$L/L_0=1$'),('large',GREEN,'-.','$L/L_0=3$')]:
        d=sel(data,model=m);x=col(d,'r');b.loglog(x,col(d,'ratio'),c=c,ls=ls,label=lab)
    xx=np.geomspace(3,140,30);b.loglog(xx,.45*(1-.02**2.5)/xx**2.5,c=GRAY,ls=':',label='outer limit, $L=L_0$')
    for ax in (a,b):
        ax.axvline(.02,c=GRAY,ls=':',lw=.65);ax.axvline(1,c=GRAY,ls=':',lw=.65);ax.legend()
    a.set(xlim=(.0005,120),ylim=(1e-9,1e5),xlabel='$r/L$',ylabel=r'growth rate $/\,\Gamma_*(L)$')
    b.set(xlim=(.0005,120),ylim=(2e-7,2),xlabel='$r/L_0$',ylabel=r'$\overline{\Gamma}(r)/\Gamma_*(r)$')
    name(a,'(a)  Radial growth with an apocenter selection');name(b,'(b)  Changing the outer source radius')
    mean_cumulative={}
    rows=[]
    all_rate=total_rate(.02,1.)
    for age,color in ((.1,PURPLE),(1.,ORANGE)):
        bins=[row for row in sel(read('finite_shells'),model='shell',kind='cohort',t_over_TL=age)
              if float(row['lo'])>=.15 and float(row['hi'])<=10.]
        lo,hi=col(bins,'lo'),col(bins,'hi')
        for r in np.unique(np.r_[lo,hi]):
            if r not in mean_cumulative:
                mean_cumulative[r]=orbit_mass(.02,1.,inside=r,order=32)
        averaged=np.array([mean_cumulative[h]-mean_cumulative[l] for l,h in zip(lo,hi)])
        ratio=col(bins,'probability')*all_rate/averaged
        error=col(bins,'se_prob')*all_rate/averaged
        ratio_ax.stairs(ratio,np.r_[lo[0],hi],baseline=None,color=color,label=rf'$t/T_L={age:g}$')
        ratio_ax.errorbar(np.sqrt(lo*hi),ratio,yerr=error,color=color,fmt='none',capsize=1.5,lw=.7)
        ratio_ax.axvline(front(.02,1.,TAU*age)[1],color=color,ls=':',lw=.8)
        rows.extend(dict(age=age,lo=l,hi=h,ratio=q,ratio_se=se,mean_rate=av)
                    for l,h,q,se,av in zip(lo,hi,ratio,error,averaged))
    emit('finite_mean_ratio',rows)
    ratio_ax.axhline(1,c=GRAY,ls='--',lw=.8,label='phase mean')
    ratio_ax.set(xscale='log',xlim=(lo[0],hi[-1]),xlabel='$r/L$',
                 ylabel=r'$\Gamma(t)/\overline{\Gamma}$ in shell',ylim=(-.08,None))
    ratio_ax.legend(loc='upper left',ncol=3,fontsize=7.5)
    name(ratio_ax,'(c)  Finite-age growth relative to the mean in identical radial shells')
    save(f,'06_growth')
def physical():
    data=read('finite_shells');f,g=setup(height=4.65,rows=2)
    for k,(model,title) in enumerate([('solar1','$M=M_\\odot$,  $L=1$ AU'),('massive','$M=10^4 M_\\odot$,  $L=100$ AU')]):
        unit,length,T=units(model)
        for row,fac,yl in [(0,1,r'$n_b$ [cm$^{-3}$]'),(1,MASS,r'$\rho_b$ [g cm$^{-3}$]')]:
            ax=g[row,k]
            for age,c,ls in zip(AGES,COLORS,STYLES):
                d=sel(data,model=model,t_over_TL=age,kind='accumulated')
                lo=col(d,'lo');hi=col(d,'hi');y=col(d,'density_rate');se=col(d,'density_rate_se')
                use=(lo>=.017)&(hi<=155)&(y>0)&(se<.14*y)
                ax.loglog(np.sqrt(lo[use]*hi[use])*length/AU,y[use]*unit*age*T*fac,c=c,ls=ls,label=f'{age:g}')
            ax.axvline(length/AU,color=GRAY,lw=.65,ls=':');ax.set_ylabel(yl)
            if row:ax.set_xlabel('$r$ [AU]')
            if row==0:name(ax,('('+'ab'[k]+')  ')+title)
            else:name(ax,('('+'cd'[k]+')  ')+'Mass density')
    g[0,0].legend(title='$t/T_L$',ncol=2,title_fontsize=8,loc='lower left',borderaxespad=.35,columnspacing=.8)
    save(f,'07_physical')
def masses():
    data=read('finite_shells');enclosed=read('enclosed');cases=read('physical_cases');f,g=setup(height=3.25);a,b=g[0]
    for age,c,st in zip(AGES,COLORS,STYLES):
        d=sel(data,model='solar1',kind='accumulated',t_over_TL=age)
        x=col(d,'hi');use=(x>.06)&(x<45)
        M=float(sel(cases,model='solar1',x=1,t_over_TL=age)[0]['total_mass_g'])
        a.loglog(x[use],M*col(d,'cumulative')[use],color=c,ls=st,label=f'{age:g}')
    d=sel(enclosed,model='solar1');x=col(d,'r');sub=(x>.06)&(x<45)
    a.loglog(x[sub],col(d,'fraction')[sub]*float(sel(cases,model='solar1',x=1,t_over_TL=.1)[0]['total_mass_g']),
             color=GRAY,ls=(0,(2,2)),lw=1.15,label='mean, 0.1')
    a.set(xlabel='$r$ [AU]',ylabel='$M_b(<r,t)$ [g]');a.legend(title='$t/T_L$',title_fontsize=8,loc='upper left',ncol=2,columnspacing=.7)
    for m,c,ls,lab in [('solar1',BLUE,'-','solar, $L=1$ AU'),('solar10',ORANGE,'--','solar, $L=10$ AU'),('massive',GREEN,'-.','$10^4 M_\\odot$, $L=100$ AU')]:
        d=sel(cases,model=m,x=1);b.loglog(col(d,'t_year'),col(d,'total_mass_g'),color=c,ls=ls,marker='o',ms=3,label=lab)
    b.set(xlabel='$t$ [yr]',ylabel='$M_b(\\mathrm{all},t)$ [g]');b.legend()
    name(a,'(a)  Enclosed mass around a solar-mass center');name(b,'(b)  Mass on all retained orbits')
    save(f,'08_mass')
def finite():
    f=plt.figure(figsize=(8.25,4.72),layout='constrained')
    gs=f.add_gridspec(2,2,height_ratios=(1.5,.75))
    a=f.add_subplot(gs[0,0]);b=f.add_subplot(gs[0,1]);phase_ax=f.add_subplot(gs[1,:])
    data=read('finite_shells');ref=sel(read('profiles'),model='shell')
    for ax,kind,lab,panel in [(a,'cohort',r'$(\partial_t n_b)/\Gamma_*(L)$','(a)  Instantaneous growth'),
         (b,'accumulated',r'$n_b/[t\Gamma_*(L)]$','(b)  Accumulated density divided by age')]:
        x=col(ref,'r');ok=(x>=.15)&(x<150);ax.loglog(x[ok],col(ref,'rate')[ok]/full_rate(1),c='#313e45',lw=2.3,label='phase mean')
        for age,c,st in zip(AGES,COLORS,STYLES):
            d=sel(data,model='shell',kind=kind,t_over_TL=age)
            step_profile(ax,d,['density_rate','density_rate_se'],1/full_rate(1),c,st,f'{age:g}',.15,149)
        ax.set(xscale='log',yscale='log',xlabel='$r/L$',ylabel=lab,xlim=(.15,140),ylim=(1e-9,45))
        ax.axvline(1,ls=':',lw=.7,c=GRAY);name(ax,panel)
    a.legend(title='$t/T_L$',title_fontsize=8,ncol=2,columnspacing=.8)
    orbit=read('one_orbit')
    for age,color,style,lab in [(.1,BLUE,'-','0.1'),(1.,GRAY,(0,(2,2)),'1, 10, 100'),
                           (1.25,ORANGE,'--','1.25'),(10.25,GREEN,'-.','10.25')]:
        group=sel(orbit,t_over_Tr=age)
        phase_ax.plot(col(group,'phase_cycles'),col(group,'occupation'),c=color,ls=style,label=lab)
    phase_ax.set(xlim=(0,1),ylim=(-.06,1.09),xlabel=r'current mean anomaly $\theta/(2\pi)$',
                 ylabel=r'$f_b/(Q_0t)$',yticks=[0,.5,1])
    phase_ax.legend(title=r'$t/T_r$',ncol=4,loc='upper center',title_fontsize=7,fontsize=7.1,
                    borderpad=0,columnspacing=1.2)
    name(phase_ax,'(c)  Fixed orbit, $a=L$ and $e=0.7$')
    save(f,'09_time')
def validation():
    f,g=setup(height=4.62,rows=2);a,b=g[0];c,d=g[1]
    totals=read('totals');den=read('density_convergence');res=read('residence_convergence')
    for H,color,mark,lab in [(np.inf,BLUE,'o','all'),(1,ORANGE,'s','$H=L$'),(2,GREEN,'^','$H=2L$')]:
        z=sel(totals,H=H)
        d.loglog(col(z,'order'),abs(col(z,'density_rel')),color=color,marker=mark,ms=3.8,label=lab)
        z=sel(den,H=H);orders=np.array([12,24,48,96]);err=[max(abs(col(sel(z,order=n),'relative'))) for n in orders]
        c.loglog(orders,err,color=color,marker=mark,ms=4,label=lab)
    for e,colr,mark in zip((.25,.65,.9),COLORS,['o','s','^']):
        z=sel(res,e=e);b.loglog(col(z,'n'),col(z,'max_cdf_error'),color=colr,marker=mark,ms=4,label=f'$e={e:g}$')
    spec=sel(read('injection_energy'),order=48)
    energy=col(spec,'binding')
    a.loglog(energy,col(spec,'local'),color=BLUE,label='birth velocity integral')
    a.loglog(energy[::5],col(spec,'orbital')[::5],ls='none',marker='o',ms=3.5,
             markerfacecolor='white',mec=ORANGE,label='orbit injection')
    a.set(xlabel=r'$E/(\mu/L)$',ylabel=r'$(\mathrm{d}\dot N/\mathrm{d}E)/(Q_0L^3\sqrt{\mu/L})$')
    a.legend(loc='lower left',fontsize=7.1)
    b.set(xlabel='time samples per orbit',ylabel='max. absolute CDF error');b.legend(fontsize=7.1)
    c.set(xlabel='quadrature order',ylabel='max. relative difference');c.legend(fontsize=7.1)
    d.set(xlabel='quadrature order',ylabel='relative error in total');d.legend(fontsize=7.1)
    for ax,label in zip((a,b,c,d),['(a)  Energy injection from two measures','(b)  Radial residence vs. Newton integration','(c)  Local velocities vs. orbital projection','(d)  Spatial mass integral vs. local births']):name(ax,label)
    save(f,'10_validation')
if __name__=='__main__':
    for fun in (mechanism,local,orbital,residence,duties,growth,physical,masses,finite,validation):fun()

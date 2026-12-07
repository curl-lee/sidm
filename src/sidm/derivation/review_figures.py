"""Additional figures for the full derivation, drawn from independent measurements."""
import numpy as np
from .make_figures import setup,save,name,read,sel,col,BLUE,ORANGE,GREEN,PURPLE,GRAY
from .radial import PI,TAU
from .experiments import units,YR
import matplotlib.pyplot as plt

def focus():
    f,g=setup(height=2.90);a,b=g[0];d=read('focusing');x=col(d,'alpha')[1:];y=col(d,'analytic')[1:]
    a.loglog(x,y,color=BLUE,label='Liouville integral')
    a.loglog(x[::4],col(d,'integral')[1:][::4],'o',ms=3.4,mfc='white',mec=ORANGE,label='speed quadrature')
    a.set(xlabel=r'$\alpha=v_{\rm esc}/(\sqrt{2}s)$',ylabel=r'$n_u/n_\infty$');a.legend()
    for esc,c in ((.5,BLUE),(1.5,ORANGE),(3.,GREEN)):
        w=np.linspace(esc,7,300)
        b.plot(w,np.sqrt(2/PI)*w*w*np.exp(-.5*(w*w-esc**2)),c=c,label=f'{esc:g}')
        b.plot([esc,esc],[0,np.sqrt(2/PI)*esc**2],c=c,lw=.7,ls=':')
    b.set(xlabel='$w/s$',ylabel=r'$(s/n_\infty)\,\mathrm{d}n_u/\mathrm{d}w$');b.legend(title='$v_{esc}/s$',title_fontsize=8)
    name(a,'(a)  Focusing enhancement');name(b,'(b)  Local speed measure')
    save(f,'focus')
def thresholds():
    f,g=setup(height=3.1);a,b=g[0];d=read('raw_local')
    for esc,c,sty in zip((.4,1.,3.,8.),[BLUE,ORANGE,GREEN,PURPLE],['o','s','^','d']):
        group=sel(d,vesc=esc,level=17,c0=-1,c1=1)
        bins=sorted([z for z in group if not (float(z['b0'])==0 and float(z['b1'])==1)],key=lambda z:float(z['b0']))
        xx=(col(bins,'b0')+col(bins,'b1'))/2
        a.errorbar(xx*(1+.012*np.log(esc)),col(bins,'rate')/col(bins,'expected'),yerr=col(bins,'se')/col(bins,'expected'),
                   c=c,fmt=sty,ms=3.4,capsize=2,label=f'{esc:g}')
    a.axhline(1,c=GRAY,ls='--',lw=.9);a.set(xlabel='$v/v_{esc}$ (bin centers)',ylabel='collision rate / uniform-ball prediction')
    a.legend(title='$v_{esc}/s$',ncol=2,title_fontsize=8);name(a,'(a)  Raw collisions in disjoint speed bins')
    inp=read('thresholds')
    for z,c,st in zip((.2,.5,.8,1.),[BLUE,ORANGE,GREEN,PURPLE],['-','--','-.',':']):
        gr=sel(inp,z=z,angle_order=320)
        b.loglog(col(gr,'vesc'),col(gr,'numerical'),c=c,ls=st,marker='o',ms=2.8,label=f'{z:g}')
    b.set(xlabel=r'$v_{\rm esc}/s$',ylabel=r'$\mathcal{C}(<b)/(n_\infty^2\sigma s)$');b.legend(title='$b/v_{esc}$',ncol=2,title_fontsize=8);name(b,'(b)  Integrated outgoing-speed thresholds')
    save(f,'gain_tests')
def states():
    f,g=setup(height=3.0);a,b=g[0];d=read('dos_volume')
    for e,color,style in zip((.06,.2,.65,2.),[BLUE,ORANGE,GREEN,PURPLE],['-','--','-.',':']):
        jj=np.linspace(0,1/np.sqrt(2*e),80)
        a.plot(jj,8*PI**2*TAU/(2*e)**1.5*jj,c=color,ls=style,label=f'{e:g}')
        ds=sel(d,Elo=e,level=17);xx=np.arange(4)+.075*np.log(e/.2);expect=col(ds,'period_integral')
        b.errorbar(xx,col(ds,'volume')/expect,yerr=col(ds,'se')/expect,fmt='o',ms=3,c=color,capsize=1.8)
    a.set(xlabel=r'$j/\sqrt{\mu L}$',ylabel=r'$g/L^2$',yscale='log');a.legend(title='$EL/\\mu$',title_fontsize=8)
    b.axhline(1,c=GRAY,lw=.8,ls='--');b.set(xticks=range(4),xticklabels=['0–0.35','0.35–0.7','0.7–1','1–1.15'],xlabel=r'$j/j_c(E_{\rm hi})$ bin',ylabel='six-dimensional volume / period integral')
    name(a,'(a)  Density of states per energy and $j$');name(b,'(b)  Finite cells, including the circular boundary');save(f,'states')
def phase():
    f,g=setup(height=2.95);a,b=g[0];d=read('phase_kernel')
    for ax,t in [(a,.1),(b,.35)]:
        z=sel(d,age=t);x=col(z,'lo');w=col(z,'hi')-x;center=x+w/2
        ax.stairs(col(z,'analytic')/w,np.r_[x,x[-1]+w[-1]],color=BLUE,label='exact age kernel')
        ax.plot(center,col(z,'sample')/w,'o',color=ORANGE,mfc='white',ms=3,label='propagated births')
        ax.plot(center,col(z,'phase_average')/w,'--',color=GRAY,label='phase mean')
        ax.set(xlabel='$r/a$',ylabel='$a$ × shell probability per radial length')
        name(ax,f'({"a" if ax is a else "b"})  Age $t/T_r={t:g}$')
    a.legend(fontsize=7);save(f,'phase_kernel')
def slope():
    f,g=setup(height=3.15);a,b=g[0];d=read('local_slopes');x=col(d,'r');y=col(d,'alpha')
    for low,hi in ((0,.02),(.02,1.),(1.,np.inf)):
        take=(x>low)&(x<hi);a.semilogx(x[take],y[take],c=BLUE)
    for v in (.5,1.5,4):a.axhline(v,c=GRAY,ls=':',lw=.7)
    for v in (.02,1.):a.axvline(v,c=GRAY,ls='--',lw=.7)
    a.set(xlabel='$r/L$',ylabel=r'$\overline{\alpha}=-\mathrm{d}\ln\overline{\Gamma}/\mathrm{d}\ln r$',ylim=(-2,8))
    df=read('finite_slopes')
    for t,c,ls in zip((.1,1.,10.,100.),[BLUE,ORANGE,GREEN,PURPLE],['-','--','-.',':']):
        z=sel(df,age=t,h=.02);b.errorbar(col(z,'r'),col(z,'alpha'),yerr=col(z,'se'),color=c,ls=ls,marker='o',ms=2.6,label=f'{t:g}')
    b.set(xscale='log',xlabel='$r/L$',ylabel=r'$\alpha_t$ (finite logarithmic difference)')
    b.legend(title='$t/T_L$',title_fontsize=8,ncol=2);name(a,'(a)  Orbital mean and sharp source edges');name(b,'(b)  Instantaneous growth, paired samples');save(f,'slopes')
def years():
    f,g=setup(height=3.15);a,b=g[0];d=read('physical_years')
    for yr,color,st in zip((.1,1.,10.,100.),[BLUE,ORANGE,GREEN,PURPLE],['-','--','-.',':']):
        z=sel(d,model='solar1',years=yr);r,n,se=col(z,'r_AU'),col(z,'number'),col(z,'number_se')
        keep=(n>0)&(se<.12*n);a.loglog(r[keep],n[keep],c=color,ls=st,label=f'{yr:g} yr')
    a.set(xlabel='$r$ [AU]',ylabel=r'$n_b$ [cm$^{-3}$]');a.legend(ncol=2,fontsize=7)
    for model,color in [('solar1',BLUE),('massive',ORANGE)]:
        for r,sty in ((.5,'-'),(2.,'--')):
            z=sel(d,model=model,r_over_L=r);n=col(z,'number');ok=n>0
            b.loglog(col(z,'years')[ok],n[ok],marker='o',ms=2.5,ls=sty,c=color,label=('solar' if model=='solar1' else r'$10^4 M_\odot$')+f', $r/L={r:g}$')
    b.set(xlabel='system age [yr]',ylabel=r'$n_b$ [cm$^{-3}$]');b.legend(fontsize=7)
    name(a,'(a)  Solar center, $L=1$ AU');name(b,'(b)  Fixed radii at common physical ages')
    save(f,'years')
def three():
    f,g=setup(height=3.05);a,b=g[0];d=read('three_methods')
    z=[w for w in sel(d,kind='mean',H=np.inf) if float(w['lo'])>0 and np.isfinite(float(w['hi']))]
    x=np.sqrt(col(z,'lo')*col(z,'hi'));orb=col(z,'orbits')
    a.axhline(1,c=BLUE,ls='-',label='orbit projection')
    a.plot(x,col(z,'local')/orb,'+',c=GREEN,label='velocity integral')
    a.errorbar(x,col(z,'collision')/orb,yerr=col(z,'collision_se')/orb,fmt='o',ms=3,c=ORANGE,capsize=2,label='raw collisions')
    a.set(xscale='log',xlabel='shell center $r/L$',ylabel='rate / orbit projection');a.legend(fontsize=7)
    for typ,c,mark in [('cohort',BLUE,'o'),('acc',ORANGE,'s')]:
        zz=[v for v in d if v['kind'].startswith(typ+'_') and v['H']=='inf' and v['lo']=='1.0']
        age=np.array([float(v['kind'].split('_')[1]) for v in zz]);rr=col(zz,'local')
        b.plot(age,rr,c=c,ls='-',label='backward, '+typ)
        b.errorbar(age*.96,col(zz,'orbits'),yerr=col(zz,'orbit_se'),c=c,fmt='+',ms=6,
                   capsize=1.5,label='phase kernel, '+typ)
        b.errorbar(age,col(zz,'collision'),yerr=col(zz,'collision_se'),c=c,fmt=mark,mfc='white',ms=4,capsize=2,label='raw, '+typ)
    b.set(xscale='log',xlabel='$t/T_L$',ylabel='shell number rate [model units]');b.legend(fontsize=7)
    name(a,'(a)  Three methods for the phase mean');name(b,'(b)  Finite age in $1<r/L<1.55$');save(f,'three_methods')
if __name__=='__main__':
    for fn in (focus,thresholds,states,phase,slope,years,three):fn()

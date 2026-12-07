"""Radial rates, through-flight opacity and projected observables."""
import numpy as np
from scipy.special import roots_laguerre
from .phase_space import PI,F0,bath,rule
from .collision_operator import CH,MET,scattering_batches,selected
def actual_bath(grid,r):
    m=grid.m;y=m.psi(r);total=bath(y)
    if m.name!='C' or not m.losscone:return total
    U,w=roots_laguerre(60)
    speed=np.sqrt(2*(y+U))
    ellcap=2*m.inner*(1+m.inner*U)
    c=np.sqrt(np.maximum(0,1-ellcap/(r*r*speed**2)))
    return 4*PI*F0*np.dot(w,speed*(1+c)/2)
def radial_channels(grid,hs,level=16):
    nr=len(grid.radius);nt=len(hs);out=np.zeros((nt,nr,6,6))
    for r,ini,end,w,ch,col in (selected(grid,*b) for b in scattering_batches(grid,level,6681)):
        ids,ei,ji,_=ini;oo,eo,jo,_=end
        shell=np.searchsorted(grid.re,r)-1;tags=6*shell+ch
        dn=(eo>0).sum(1)-(ei>0).sum(1)
        eb=(np.maximum(eo,0)-np.maximum(ei,0)).sum(1)
        jj=(jo*(eo>0)-ji*(ei>0)).sum(1)
        retained=(eo*(oo<grid.n)-ei*(ids<grid.n)).sum(1)
        vals=(np.ones(len(w)),dn,eb,jj,retained,(oo<grid.n).sum(1)-(ids<grid.n).sum(1))
        for it,h in enumerate(hs):
            weights=np.r_[h,1.][ids].prod(1)*w
            for im,v in enumerate(vals):
                out[it,:,:,im]+=np.bincount(tags,weights=weights*v,minlength=nr*6).reshape(nr,6)
    return out/grid.vol[None,:,None,None]
def projection(re,mass,xi):
    """Uniform density in each reconstructed spherical shell. Analytic Abel integral."""
    xi=np.atleast_1d(xi)[:,None];a,b=re[:-1],re[1:]
    den=mass/(4*PI*np.diff(re**3)/3)
    path=lambda r:np.sqrt(np.maximum(0,r*r-xi*xi))
    sigma=2*(path(b)-path(a))@den
    cyl=lambda r: r**3-path(r)**3
    m2=4*PI/3*(cyl(b)-cyl(a))@den
    return sigma,m2
def fly_depth(grid,hs,rperi=None,U=1.):
    """Optical depth/kappa on a complete through-flyby U, p. Direct angular velocity quadrature."""
    m=grid.m;p=max(m.win_low,.8) if rperi is None else rperi
    if U<=0 or p<=0:raise ValueError('a free flyby requires positive energy and periapsis')
    if m.name=='C' and p<=m.inner:raise ValueError('this trajectory reaches the absorbing center')
    hi=m.win_high
    if p>=hi:return np.zeros(len(hs))
    lo=max(p,m.win_low);L2=2*p*p*(m.psi(p)+U)
    t,wt=rule(26);r=lo+(hi-lo)*t*t;dr=2*(hi-lo)*t*wt
    # Integrate over the occupied local bound basis with its tangential azimuth and both signs.
    te,we=rule(8);z,wz=rule(8);ph=2*PI*(np.arange(12)+.5)/12
    resp=np.zeros(grid.n);free=0.;eu,wu=roots_laguerre(26)
    for rr,dd in zip(r,dr):
        y=m.psi(rr);v=np.sqrt(2*(y+U));vt=np.sqrt(L2)/rr;vr=np.sqrt(v*v-vt*vt)
        time=2*dd/vr
        su=np.sqrt(2*(y+eu))
        cap=np.ones_like(su)
        if m.name=='C' and m.losscone:
            cap=np.sqrt(np.maximum(0,1-2*m.inner*(1+m.inner*eu)/(rr*su)**2))
        c=-1+(1+cap[:,None])*z;st=np.sqrt(1-c*c)
        def relative(radial):
            dot=radial*c[:,:,None]+vt*st[:,:,None]*np.cos(ph)
            return np.sqrt(np.maximum(0,v*v+su[:,None,None]**2-2*su[:,None,None]*dot))
        rel=(relative(vr)+relative(-vr))/2
        free+=time*4*PI*F0*np.sum(wu[:,None]*su[:,None]*wz*(1+cap[:,None])/2*rel.mean(-1))
        for ia,(xl,xh) in enumerate(zip(grid.xe[:-1],grid.xe[1:])):
            dx=min(xh,y)-xl
            if dx<=0:continue
            x=xl+dx*te;s=np.sqrt(2*(y-x));ll,hh=m.bounds(x)
            cc=np.sqrt(np.maximum(0,1-(ll[:,None]+(hh-ll)[:,None]*grid.ue)/(rr*s[:,None])**2))
            # c>0 with both radial signs equally populated.
            gap=-np.diff(cc,axis=1)
            ct=cc[:,1:,None]+gap[:,:,None]*z
            st=np.sqrt(1-ct*ct)
            tang=vt*st[:,:,:,None]*np.cos(ph)
            def speed(sign):
                return np.sqrt(np.maximum(0,v*v+s[:,None,None,None]**2-
                          2*s[:,None,None,None]*(sign*vr*ct[:,:,:,None]+tang)))
            g=((speed(1)+speed(-1))/2).mean(-1)@wz
            resp[ia*grid.nj:(ia+1)*grid.nj]+=time*4*PI*F0*dx*np.sum((we*s*np.exp(x))[:,None]*gap*g,axis=0)
    return free+hs@resp

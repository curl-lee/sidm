"""Independent density-of-states volume, local logarithmic slopes and orbit tests."""
import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx
from .radial import (PI, TAU, intervals, velocity_rate, backward_values, front, full_rate,
                    radial_cdf, occupation)
from .raw_collision import sample, direction, summarize, kepler_radius
from .incoming_quadrature import incoming_quadrature
from .experiments import emit, units, MASS, AU, YR, MODELS

def focusing_gain():
    rows=[]
    for alpha in np.r_[0.,np.geomspace(.02,30,42)]:
        # Change w to (w²-v_esc²)/(2s²), integrate the Liouville velocity measure.
        num=2/np.sqrt(PI)*quad(lambda u:np.sqrt(alpha*alpha+u)*np.exp(-u),0,np.inf,
                                epsabs=2e-12,epsrel=2e-12)[0]
        rows.append(dict(alpha=alpha,analytic=erfcx(alpha)+2*alpha/np.sqrt(PI),integral=num))
    emit('focusing',rows)
    rows=[]
    for esc in (.4,1.,3.,8.):
        for z in (.2,.5,.8,1.):
            for n,k in ((64,80),(128,160),(192,320)):
                b=esc*z;pred=4/(3*PI)*b**3
                num=incoming_quadrature(esc,b,n=n,nangle=k)
                rows.append(dict(vesc=esc,z=z,radial_order=n,angle_order=k,numerical=num,
                                 theory=pred,relative=num/pred-1))
    emit('thresholds',rows)

def dos():
    groups={}
    for idx,E1 in enumerate((.06,.2,.65,2.)):
        E2=1.5*E1;jref=1/np.sqrt(2*E2);rmax=1/E1
        volume=32*PI**2/9*2**1.5*rmax**1.5
        for rep in range(10):
            u=sample(rep,17,6,101+idx)
            r=rmax*u[:,0]**(2/3);z=np.cbrt(u[:,1])
            xyz=r[:,None]*direction(2*u[:,2]-1,TAU*u[:,3])
            vel=(np.sqrt(2/r)*z)[:,None]*direction(2*u[:,4]-1,TAU*u[:,5])
            E=1/r-.5*np.einsum('ij,ij->i',vel,vel)
            j=np.linalg.norm(np.cross(xyz,vel),axis=1)
            for l,h in ((0,.35),(.35,.7),(.7,1.),(1.,1.15)):
                keep=(E>=E1)&(E<E2)&(j>=jref*l)&(j<jref*h)
                for power in (13,15,17):
                    groups.setdefault((E1,E2,l*jref,h*jref,power),[]).append(volume*keep[:2**power].mean())
    rows=[]
    for (E1,E2,l,h,power),vals in groups.items():
        # Integrate j analytically in a finite cell, then use E quadrature.
        cuts=[q for j in (l,h) if j>0 and E1<(q:=1/(2*j*j))<E2]
        theory=quad(lambda E:4*PI**2*TAU/(2*E)**1.5*max(0,min(h*h,1/(2*E))-l*l),
                    E1,E2,points=cuts,epsabs=1e-13,epsrel=2e-12)[0]
        mean,se=summarize(vals)
        rows.append(dict(Elo=E1,Ehi=E2,jlo=l,jhi=h,level=power,volume=mean,se=se,period_integral=theory))
    emit('dos_volume',rows)

def kernel_shape(y,n=64):
    if y==1:return np.inf
    if y>1:return kernel_shape(1/y,n)/np.sqrt(y)
    u,wu=intervals([1/(1+y)],0.,1.,n)
    A=1-u;B=y*(1-y*u)
    difference=(1-y)*abs(1-(1+y)*u)
    angular=np.arcsinh(np.sqrt(np.minimum(A,B)/difference))
    return 3*y/PI*np.sum(wu*u**1.5*angular)

def slopes():
    R,L=.02,1.
    rows=[]
    radii=np.unique(np.r_[np.geomspace(2e-4,1000,145),.002,.012,.08,.2,.5,.9,1.1,2,10.,100.,
                          R*(1+np.r_[-.03,-.003,-.0001,.0001,.003,.03]),
                          L*(1+np.r_[-.03,-.003,-.0001,.0001,.003,.03])])
    for r in radii:
        if r in (R,L):continue
        rate=velocity_rate(r,R,L,order=36);frac=rate/full_rate(r)
        x=R/r;y=L/r
        alpha=1.5+(y*kernel_shape(y)-x*kernel_shape(x))/frac
        h=min(.001,.14*abs(np.log(r/R)),.14*abs(np.log(r/L)))
        def central(delta):
            return -(np.log(velocity_rate(r*np.exp(delta),R,L,order=40))-
                     np.log(velocity_rate(r*np.exp(-delta),R,L,order=40)))/(2*delta)
        rows.append(dict(r=r,gamma=rate,ratio=frac,alpha=alpha,step=h,
                         diff=central(h),diff_half=central(h/2)))
    emit('local_slopes',rows)
    rows=[]
    for age in (.1,1.,10.,100.):
        for r in (.1,.3,.8,1.2,2.,4.):
            for h in (.04,.02):
                t=TAU*age;rp=r*np.exp(h);rm=r*np.exp(-h)
                if rp>=front(R,L,t)[1]:continue
                vals=[]
                for rep in range(8):
                    u=sample(rep,15,2,145)
                    z=np.cbrt(u[:,0]);c=2*u[:,1]-1
                    lo=full_rate(rm)*backward_values(rm,z,c,t,R,L)[0].mean()
                    hi=full_rate(rp)*backward_values(rp,z,c,t,R,L)[0].mean()
                    vals.append((lo,hi))
                arr=np.array(vals);lo,hi=arr.mean(0)
                if min(lo,hi)<=0:continue
                alpha=-np.log(hi/lo)/(2*h)
                # Delta-method for the paired estimates with their covariance.
                lin=(arr[:,0]/lo-arr[:,1]/hi)/(2*h)
                rows.append(dict(age=age,r=r,h=h,alpha=alpha,se=lin.std(ddof=1)/np.sqrt(len(lin))))
    emit('finite_slopes',rows)

def timestep():
    rows=[]
    for e in (.3,.8,.95):
        p=1-e;start=np.array([p,0.,0.,np.sqrt((1+e)/p)])
        def rhs(y):
            x,ypos,vx,vy=y
            acc=-(x*x+ypos*ypos)**(-1.5)
            return np.array([vx,vy,acc*x,acc*ypos])
        for n in ((512,1024,2048,4096,8192,16384,32768) if e>.9 else (512,1024,2048,4096)):
            dt=TAU/n;state=start.copy();rs=[]
            for _ in range(n):
                k1=rhs(state);k2=rhs(state+.5*dt*k1);k3=rhs(state+.5*dt*k2);k4=rhs(state+dt*k3)
                state+=dt*(k1+2*k2+2*k3+k4)/6
                rs.append(np.hypot(*state[:2]))
            rtrue=kepler_radius(np.arange(1,n+1)*dt,1.,p)
            energy=.5*np.dot(state[2:],state[2:])-1/rs[-1]
            rows.append(dict(e=e,n=n,dt_over_T=1/n,max_dr_over_a=np.max(abs(rs-rtrue)),
                         end_pos=np.linalg.norm(state[:2]-start[:2]),rel_energy=abs(2*energy+1)))
    emit('ode_steps',rows)

def physical_time():
    rows=[]
    for name in ('solar1','massive'):
        unit,length,T=units(name);R,L,_=MODELS[name]
        for yrs in (.1,.3,1.,3.,10.,30.,100.):
            dt=yrs*YR;time=TAU*dt/T
            for r in np.unique(np.r_[np.geomspace(.04,15,36),.5,1.,2.]):
                vals=[]
                if r>=front(R,L,time)[1]:
                    vals=np.zeros((8,2))
                else:
                    for rep in range(8):
                        u=sample(rep,12,2,194)
                        now,cum=backward_values(r,np.cbrt(u[:,0]),2*u[:,1]-1,time,R,L)
                        vals.append((now.mean(),cum.mean()))
                mean,se=summarize(vals);scale=full_rate(r)*unit
                rows.append(dict(model=name,years=yrs,r_over_L=r,r_AU=r*length/AU,
                      gamma=scale*mean[0],gamma_se=scale*se[0],number=scale*dt*mean[1],
                      number_se=scale*dt*se[1],rho=scale*dt*mean[1]*MASS))
    emit('physical_years',rows)

if __name__=='__main__':
    focusing_gain()
    dos()
    timestep()
    slopes()
    physical_time()

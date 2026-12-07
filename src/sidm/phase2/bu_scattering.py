"""Mixed-pair rates, terminal energy and angular-momentum yields. GM=s=n=sigma=1."""
import numpy as np
from sidm.collision_rates import self_capture_rate, ejection_rate
from scipy.special import roots_laguerre
from .common import PI,TAU,F0,K,norm2,rule,leg,sample,direction,scatter,mean_se

def rates(x,y):
    x,y=np.broadcast_arrays(np.asarray(x),np.asarray(y))
    if np.any(x<0) or np.any(x>y):raise ValueError('target requires 0 <= x <= y')
    cap=self_capture_rate(x)
    ej=ejection_rate(x)
    total=K*(2+2*y+2*(y-x)/3)
    return np.array([cap,total-cap-ej,ej,total,2*K*(x-1)])

def quadrature(x,y,order):
    """Forward integration over unbound kinetic excess and true opening angle."""
    zz,ww=rule(0,x,order)
    tail,tw=roots_laguerre(order)
    z=np.r_[zz,x+tail]
    weights=np.r_[ww*np.exp(-zz),np.exp(-x)*tw]
    v=np.sqrt(2*(y-x)); w=np.sqrt(2*(y+z))[:,None]
    c,wc=leg(order)
    rel=np.sqrt(v*v+w*w-2*v*w*c)
    double_d=.5*rel*np.sqrt(v*v+w*w+2*v*w*c)
    b=(x-z[:,None])/double_d
    pref=4*PI*F0*weights[:,None]*w*rel*wc/2
    cap=np.sum(pref*np.clip(b,0,1)); ej=np.sum(pref*np.clip(-b,0,1))
    total=pref.sum()
    return np.array([cap,total-cap-ej,ej,total,cap-ej])

def direct_rates(x,y,draw):
    v=np.zeros((len(draw),3))
    v[:,2]=np.sqrt(2*(y-x))
    z=-np.log1p(-draw[:,0]); speed=np.sqrt(2*(y+z))
    w=speed[:,None]*direction(2*draw[:,1]-1,TAU*draw[:,2])
    one,two,rel=scatter(v,w,direction(2*draw[:,3]-1,TAU*draw[:,4]))
    n=(norm2(one)<2*y).astype(int)+(norm2(two)<2*y)
    weight=4*PI*F0*speed*rel
    return np.column_stack([weight*(n==2),weight*(n==1),weight*(n==0),weight,weight*(n-1)])

def pair_params(v,w,y):
    V=(v+w)/2; q=np.sqrt(norm2(v-w))/2
    vv=np.sqrt(norm2(V))
    return y-(vv**2+q*q)/2,vv*q,vv,q,V[2]/vv if vv else 0.

def conditional_moments(v,w,r,n=128):
    """Raw summed moments over bound daughters, plus yield above x=1."""
    y=1/r
    m,d,V,q,k=pair_params(v,w,y)
    if d==0:raise ValueError('use the monoenergetic limit for this diagnostic')
    # c=cos(V,n); both terminal labels have the same marginal.
    hi=min(1.,m/d)
    if hi<=-1:return np.zeros(5)
    bounds=sorted({-1.,hi,*[point for point in ((m-1)/d,) if -1<point<hi]})
    phi,wphi=rule(0,TAU,n)
    moments=np.zeros(5)
    for low,up in zip(bounds,bounds[1:]):
        c,wc=rule(low,up,n)
        e=m-d*c; speed2=2*(y-e)
        a=(V+q*c)*k; b=q*np.sqrt((1-k*k)*(1-c*c))
        vr=a[:,None]+b[:,None]*np.cos(phi)
        js=r*np.sqrt(np.maximum(0,speed2[:,None]-vr**2))
        avg_j=js@(wphi/TAU)
        avg_j2=r*r*(speed2-a*a-b*b/2)
        moments+=np.array([wc.sum(),wc@e,wc@avg_j,wc@avg_j2,wc@(e>1)])
    return moments

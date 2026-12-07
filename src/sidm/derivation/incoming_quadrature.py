"""Independent quadrature in incoming speeds and their opening angle.
No analytic COM radial integral or final capture-rate formula is used here.
Set s=n_inf=sigma=1; a is v_esc/s, b is the outgoing speed threshold.
"""
import numpy as np
from scipy.special import roots_laguerre, roots_legendre

def incoming_quadrature(a,b=None,n=96,nangle=80):
    b=a if b is None else b
    t,wt=roots_laguerre(n)
    z,wz=roots_legendre(nangle)
    w=np.sqrt(a*a+2*t)
    total=0.
    for w1,ww1 in zip(w,wt):
        w2=w[:,None]
        S=w1*w1+w2*w2
        product=w1*w2
        mmax=np.minimum(1.,np.sqrt(np.maximum(b*b*(S-b*b),0))/product)
        cosine=mmax*z
        rel=np.sqrt(np.maximum(S-2*product*cosine,0))
        V=.5*np.sqrt(S+2*product*cosine)
        q=.5*rel
        B=2*V*q
        # Angular probability obtained from outgoing speed-squared intervals.
        P=np.clip((B-S/2+b*b)/B,0,1)
        ang=np.sum(wz*rel*P,axis=1)*mmax[:,0]
        total+=ww1*w1*np.sum(wt*w*ang)
    return total/(2*np.pi)

"""Finite-age radial probabilities for a single orbit, checked by actual births."""
import numpy as np
from .raw_collision import kepler_radius,sample,summarize
from .radial import PI,TAU,radial_cdf
from .experiments import emit

def overlaps(a,b,c,d):
    return max(0.,min(b,d)-max(a,c))

def integrated_overlap(birth,target,age):
    """Exact area of the translated phase intersections, angles measured in turns."""
    n=np.floor(age)
    remainder=age-n
    birth_size=sum(b-a for a,b in birth)
    target_size=sum(d-c for c,d in target)
    area=n*birth_size*target_size
    for a,b in birth:
        for lo,hi in target:
            for copy in (-1,0,1,2):
                c,d=lo+copy,hi+copy
                # The intersection length is linear between these four corners.
                breaks=sorted({0.,remainder,*[x for x in (c-b,c-a,d-b,d-a) if 0<x<remainder]})
                lengths=[overlaps(a+s,b+s,c,d) for s in breaks]
                area+=sum(.5*(v+w)*(t-s) for s,t,v,w in
                          zip(breaks,breaks[1:],lengths,lengths[1:]))
    return area/(age*birth_size)

def run():
    a,e=1.,.7;p=a*(1-e)
    # This validation orbit crosses both boundaries of its own source.
    R,L=.6,1.15
    left=PI*radial_cdf(R,a,p);right=PI*radial_cdf(L,a,p)
    birth=[(left,right),(-right,-left)]
    edges=np.linspace(p,2*a-p,33);m=np.array([PI*radial_cdf(b,a,p) for b in edges])
    rows=[]
    accumulated=[]
    for age in (0.,.1,.35,1.,1.25,10.,100.):
        shift=TAU*(age%1.)
        def cdf(c):
            return sum(overlaps(l,h,-c-shift+k*TAU,c-shift+k*TAU)
                       for l,h in birth for k in (-1,0,1,2))/(2*(right-left))
        expected=np.diff([cdf(c) for c in m])
        vals=[]
        for rep in range(8):
            u=sample(rep,15,2,230)
            phase=(left+(right-left)*u[:,0])*np.where(u[:,1]>.5,1.,-1.)
            r=kepler_radius(phase+shift,a,p)
            vals.append(np.histogram(r,bins=edges)[0]/len(r))
        mean,se=summarize(vals)
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            rows.append(dict(age=age,lo=lo,hi=hi,analytic=expected[i],sample=mean[i],se=se[i],
                             phase_average=(m[i+1]-m[i])/PI,normalization=expected.sum()))
        if age==0:continue
        births=[(l/TAU,h/TAU) for l,h in birth]
        analytic=np.array([integrated_overlap(births,[(l/TAU,h/TAU),(-h/TAU,-l/TAU)],age)
                           for l,h in zip(m,m[1:])])
        draws=[]
        for rep in range(8):
            u=sample(rep,16,3,286)
            ini=(left+(right-left)*u[:,0])*np.where(u[:,1]>.5,1.,-1.)
            r=kepler_radius(ini+TAU*age*u[:,2],a,p)
            draws.append(np.histogram(r,bins=edges)[0]/len(r))
        mean,se=summarize(draws)
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            accumulated.append(dict(age=age,lo=lo,hi=hi,analytic=analytic[i],sample=mean[i],
                                    se=se[i],normalization=analytic.sum()))
    emit('phase_kernel',rows)
    emit('accumulated_kernel',accumulated)
if __name__=='__main__':run()

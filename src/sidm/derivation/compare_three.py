"""Compare different physical constructions using identical finite-volume bins."""
import csv
import numpy as np
from .radial import PI, TAU, total_rate, velocity_rate, orbit_mass, intervals, backward_values, front
from .raw_collision import R,L,EDGES,sample,summarize
from .experiments import OUT,emit

def projected_rates(lo,hi,H):
    def orbit(b):
        return orbit_mass(R,L,H,inside=b,order=32) if b>0 else 0.
    a,b=lo,min(hi,H)
    if b<=a:return 0.,0.
    z,w=intervals([R/(1+R),.5],a/(1+a),b/(1+b) if np.isfinite(b) else 1.,32)
    radius=z/(1-z)
    v=sum(4*PI*r*r*velocity_rate(r,R,L,H,order=32)*wt/(1-d)**2 for r,d,wt in zip(radius,z,w))/PI**2
    return (orbit(hi)-orbit(lo))/PI**2,v

def run():
    with (OUT/'raw_orbits.csv').open() as f:raw=list(csv.DictReader(f))
    with (OUT/'finite_projection.csv').open() as f:
        projection={(z['kind'],float(z['age']),float(z['H']),float(z['lo']),float(z['hi'])):z
                    for z in csv.DictReader(f) if z['level']=='16'}
    keys={(z['kind'],float(z['H']),float(z['lo']),float(z['hi'])):z for z in raw if z['level']=='17'}
    rows=[]
    for H in (np.inf,2.):
        for lo,hi in zip(EDGES[:-1],EDGES[1:]):
            orbit,vel=projected_rates(lo,hi,H)
            d=keys['mean',H,lo,hi]
            rows.append(dict(kind='mean',H=H,lo=lo,hi=hi,orbits=orbit,orbit_se=0.,local=vel,local_se=0.,
                             collision=float(d['number_rate']),collision_se=float(d['se'])))
        for age in (.1,1.,10.,100.):
            for lo,hi in ((.35,.61),(1.,1.55),(1.55,2.5)):
                top=min(hi,H,front(R,L,TAU*age)[1])
                if top<=lo:vals=np.zeros((8,2))
                else:
                    vals=[]
                    weight=total_rate(lo,top)/PI**2
                    for rep in range(8):
                        u=sample(rep,15,3,201)
                        r=(lo**1.5+(top**1.5-lo**1.5)*u[:,0])**(2/3)
                        now,acc=backward_values(r,np.cbrt(u[:,1]),2*u[:,2]-1,TAU*age,R,L,H)
                        vals.append((weight*now.mean(),weight*acc.mean()))
                mean,se=summarize(vals)
                for k,prefix in enumerate(('cohort','acc')):
                    kind=f'{prefix}_{age:g}'
                    d=keys[kind,H,lo,hi]
                    pr=projection[prefix,age,H,lo,hi]
                    rows.append(dict(kind=kind,H=H,lo=lo,hi=hi,orbits=pr['rate'],orbit_se=pr['se'],local=mean[k],
                                     local_se=se[k],collision=float(d['number_rate']),collision_se=float(d['se'])))
    emit('three_methods',rows)
if __name__=='__main__':run()

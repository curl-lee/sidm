"""Independent net flux through L compared with the outward cohort fraction."""
import csv
import numpy as np
from .radial import PI, TAU, backward_values, full_rate, total_rate
from .finite_age import samples, RATIOS, REPEATS
from .experiments import emit, OUT

def run():
    with (OUT/'finite_convergence.csv').open() as f:
        reference={float(row['ratio']):float(row['outside_L']) for row in csv.DictReader(f)
                   if row['kind']=='cohort' and row['level']=='17'}
    rows=[]
    for age in RATIOS:
        time=age*TAU
        reps=[]
        for rep in range(REPEATS):
            u=samples(rep,17,2,44);z=np.cbrt(u[:,0]);c=u[:,1]
            plus=backward_values(1.,z,c,time,.02,1.)[1]
            minus=backward_values(1.,z,-c,time,.02,1.)[1]
            current=(4*PI*full_rate(1.)*time/total_rate(.02,1.)
                     *np.sqrt(2)*z*c*.5*(plus-minus))
            reps.append([current[:2**n].mean() for n in (13,15,17)])
        for n,value,error in zip((13,15,17),np.mean(reps,axis=0),np.std(reps,axis=0,ddof=1)/np.sqrt(REPEATS)):
            rows.append(dict(age=age,level=n,flux_fraction=value,se=error,
                             forward_cohort_outside=reference[age]))
    emit('flux',rows)
if __name__=='__main__':run()

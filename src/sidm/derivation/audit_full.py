"""Audit the full derivation against raw experiments and exact edge cases."""
import csv
import json
import math
from itertools import combinations
import numpy as np
from .experiments import OUT
from .radial import TAU, backward_values, occupation, radius_from_mean, radial_cdf

def table(name):
    with (OUT/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))

def number(row,key):
    return float(row[key])

def deviations(rows,estimate,reference):
    result={}
    for level in (13,15,17):
        group=[row for row in rows if int(row['level'])==level]
        relative=[abs(number(z,estimate)/number(z,reference)-1) for z in group]
        standardized=[abs(number(z,estimate)-number(z,reference))/number(z,'se') for z in group]
        result[str(level)]={'max_relative':max(relative),'max_standard_errors':max(standardized)}
    return result

def edge_cases():
    for radius,expected in ((.01,0.),(.02,1.),(.34,1.),(1.,1.),(1.01,0.)):
        assert occupation(radius,radius,.02,1.,radius)==expected
        for age in (0.,.1,1.,1.25,100.):
            rates=backward_values(radius,np.sqrt(.5),0.,age*TAU,.02,1.,radius)
            np.testing.assert_array_equal(rates,[expected,expected])
            assert occupation(radius,radius,.02,1.,np.nextafter(radius,0))==0
    for radius in (.02,1.):
        for cosine in (-.5,.5):
            rates=backward_values(radius,.8,cosine,0.,.02,1.)
            np.testing.assert_array_equal(rates,[1.,1.])
    ratios=[]
    for inner in (0.,1e-15,1e-9,1e-3):
        for psi in (1e-14,1e-8,1e-3,.2,2.):
            # Series for psi-sin(psi), independent of the Newton initial bound.
            diff=sum((-1)**(k+1)*psi**(2*k+1)/math.factorial(2*k+1) for k in range(1,16))
            mean=inner*psi+(1-inner)*diff
            for a in (1.,1e8):
                expected=a*(inner+2*(1-inner)*np.sin(psi/2)**2)
                ratios.append(abs(float(radius_from_mean(-mean,a,a*inner))/expected-1))
    assert max(ratios)<1e-12
    return max(ratios)

def shell_kernel():
    # A second evaluation of the analytic positive-part primitive in report §9.
    a,e,R,L=1.,.7,.6,1.15
    p=a*(1-e)
    def window(x,y):
        l=.5*radial_cdf(x,a,p);u=.5*radial_cdf(y,a,p)
        return ((l,u),(-u,-l))
    birth=window(R,L);f=sum(h-l for l,h in birth)
    err=[]
    for row in table('accumulated_kernel'):
        age=number(row,'age');obs=window(number(row,'lo'),number(row,'hi'))
        n=int(age);rem=age-n
        value=n*f*sum(h-l for l,h in obs)
        for l,u in birth:
            for c,d in obs:
                for k in (-1,0,1,2):
                    def G(s):
                        h=lambda x:max(x,0.)**2/2
                        return h(s+u-c-k)-h(s+l-c-k)-h(s+u-d-k)+h(s+l-d-k)
                    value+=G(rem)-G(0.)
        err.append(abs(value/(age*f)-number(row,'analytic')))
    assert max(err)<2e-12
    return max(err)

def run():
    out={'circle_closed_window':'passed','near_radial_max_relative_radius':edge_cases(),
         'accumulated_primitive_vs_piecewise_linear':shell_kernel()}
    for tag,field,pred in [('raw_local','rate','expected'),('dos_volume','volume','period_integral')]:
        out[tag]=deviations(table(tag),field,pred)
    assert out['raw_local']['17']['max_relative']<.04
    assert out['dos_volume']['17']['max_relative']<.01
    for tag in ('phase_kernel','accumulated_kernel'):
        rows=table(tag)
        out[tag]={'max_normalization_error':max(abs(number(z,'normalization')-1) for z in rows),
                  'max_absolute_bin_error':max(abs(number(z,'analytic')-number(z,'sample')) for z in rows)}
        assert out[tag]['max_normalization_error']<1e-14
        assert out[tag]['max_absolute_bin_error']<.001
    out['incoming_max_relative_by_angular_order']={k:max(abs(number(z,'relative')) for z in table('thresholds')
                                      if z['angle_order']==k) for k in ('80','160','320')}
    assert out['incoming_max_relative_by_angular_order']['320']<2e-7
    out['focusing_max_relative']=max(abs(number(z,'integral')/number(z,'analytic')-1) for z in table('focusing'))
    out['slope_max_absolute_halfstep']=max(abs(number(z,'alpha')-number(z,'diff_half')) for z in table('local_slopes'))
    assert out['slope_max_absolute_halfstep']<.001
    errors={'orbits':'orbit_se','local':'local_se','collision':'collision_se'}
    all_rows=table('three_methods')
    out['shell_cross_checks']={}
    for kind in ('mean','cohort','acc'):
        group=[z for z in all_rows if z['kind'].startswith(kind)]
        checked={}
        for first,second in combinations(errors,2):
            zscores=[]
            for z in group:
                abserr=abs(number(z,first)-number(z,second))
                se=np.hypot(number(z,errors[first]),number(z,errors[second]))
                if se>0:zscores.append(abserr/se)
                elif number(z,first)==0:assert number(z,second)==0
                else:assert abserr/number(z,first)<2e-8
            if zscores:checked[first+' vs '+second]=max(zscores)
        assert max(checked.values())<4
        out['shell_cross_checks'][kind]=checked
    # Endpoint and tail convergence in position space, independent of the local slope.
    tails=table('outer_cutoff')
    out['outer_cutoff_3000L_ratio']=number(tails[-1],'tail_ratio')
    assert abs(out['outer_cutoff_3000L_ratio']-1)<.001
    orbit=max((z for z in table('ode_steps') if z['e']=='0.95'),key=lambda z:int(z['n']))
    out['orbit_RK4_e095_radius']=number(orbit,'max_dr_over_a')
    assert out['orbit_RK4_e095_radius']<1e-6
    out['residence_cdf_absolute']=max(number(z,'max_cdf_error') for z in table('residence_convergence') if z['n']=='32768')
    for row in table('physical_years'):
        assert number(row,'number')>=0 and number(row,'gamma')>=0
        if row['model']=='massive' and row['years']=='1.0' and row['r_over_L']=='2.0':
            assert number(row,'number')==0
    (OUT/'full_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    run()

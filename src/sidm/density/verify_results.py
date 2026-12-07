"""Cross-check the saved curves, finite-age probabilities and physical tables."""
import csv
import json
import numpy as np
from .radial import PI, TAU, front, full_rate, velocity_rate
from .experiments import OUT, CASES, MASS, units

def data(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def number(row,field):
    return float(row[field])

def audit():
    prof=data('profiles');totals=data('totals')
    for z in prof:
        assert -1e-12<=number(z,'ratio')<=1+1e-10
        if z['model'] in ('halo1','halo2') and number(z,'r')>=int(z['model'][-1]):
            assert number(z,'rate')==0
    gamma_err=max(abs(number(z,'relative')) for z in data('density_convergence') if z['order']=='96')
    count_err=max(abs(number(z,'density_rel')) for z in totals if z['order']=='32')
    assert gamma_err<4.01e-7 and count_err<7.86e-10
    assert max(abs(number(z,'relative')) for z in data('injection_energy') if z['order']=='48')<1.2e-13
    ideal=data('ideal')
    for z in ideal:
        for field in ['velocity','orbit']:
            assert abs(number(z,field)/number(z,'analytic')-1)<2e-12
    assert max(abs(number(z,'relative')) for z in data('collision') if z['order']=='320')<1.08e-7

    bins=data('finite_shells')
    groups={}
    for z in bins:
        groups.setdefault((z['model'],number(z,'t_over_TL'),z['kind']),[]).append(z)
    for (model,age,kind),g in groups.items():
        assert abs(sum(number(z,'probability') for z in g)-1)<2e-15
        assert np.min(np.diff([number(z,'cumulative') for z in g]))>=-2e-15
        for z in g:
            if number(z,'lo')>=front(0,1,age*TAU)[1]:assert number(z,'probability')==0

    distances=[]
    for z in data('backward_checks'):
        if z['group']!='shell' or z['level']!='17':continue
        for kind,val,err in [('cohort','growth_fraction','growth_se'),('accumulated','accum_fraction','accum_se')]:
            g=groups[('shell',number(z,'ratio'),kind)]
            w=next(row for row in g if np.isclose(number(row,'lo'),number(z,'lo')) and np.isclose(number(row,'hi'),number(z,'hi')))
            delta=abs(number(w,'probability')-number(z,val))
            distances.append(delta/np.hypot(number(w,'se_prob'),number(z,err)))
    assert max(distances)<4
    flux=data('flux');forward=data('finite_convergence')
    flux_z=[]
    for z in flux:
        if z['level']!='17':continue
        w=next(a for a in forward if a['level']=='17' and a['kind']=='cohort' and number(a,'ratio')==number(z,'age'))
        flux_z.append(abs(number(z,'flux_fraction')-number(w,'outside_L'))/np.hypot(number(z,'se'),number(w,'se_outside_L')))
    assert max(flux_z)<2
    physical=data('physical_cases');exact=data('physical_exact')
    for z in exact:
        np.testing.assert_allclose(number(z,'rho_g_cm3'),MASS*number(z,'n_cm3'),rtol=5e-15,atol=0)
        if number(z,'r_over_L')>front(0,1,TAU*number(z,'t_over_TL'))[1]:
            assert number(z,'n_cm3')==0 and number(z,'growth_cm3_s')==0
    printed={}
    for model in CASES:
        z=next(x for x in physical if x['model']==model and number(x,'t_over_TL')==1 and number(x,'x')==1)
        q=next(x for x in exact if x['model']==model and number(x,'t_over_TL')==1 and number(x,'r_over_L')==1)
        w=next(x for x in groups[model,1.,'accumulated'] if number(x,'hi')==1)
        np.testing.assert_allclose(number(z,'total_mass_g'),units(model)[2]*number(z,'total_mass_g_s'),rtol=5e-15)
        printed[model]={'rate_g_s':number(z,'total_mass_g_s'),'enclosed_g':number(w,'cumulative')*number(z,'total_mass_g'),
                        'growth_cm-3_s-1':number(q,'growth_cm3_s'),'n_cm-3':number(q,'n_cm3')}
    s=json.loads((OUT/'slopes.json').read_text())
    assert abs(s['ideal_log_slope']+1.5)<1e-13 and abs(s['far_log_slope']+4)<.004
    small,large=1e-5,1e4
    inner=velocity_rate(small,.02,1,order=36)/full_rate(small)/(9/8*small*(1/.02-1))
    outer=velocity_rate(large,.02,1,order=36)/full_rate(large)/(.45*(1-.02**2.5)/large**2.5)
    assert abs(inner-1)<.001 and abs(outer-1)<.001
    refined=[z for z in data('outer_bin_check') if z['level']=='18']
    local_z=abs(number(refined[0],'fraction')-number(refined[1],'fraction'))/np.hypot(
        number(refined[0],'se'),number(refined[1],'se'))
    assert local_z<2
    masses=data('physical_shells')
    for model in CASES:
        z=next(c for c in masses if c['model']==model and float(c['t_over_TL'])==1 and float(c['r_out_AU'])==units(model)[1]/1.495978707e13)
        np.testing.assert_allclose(number(z,'enclosed_mass_g'),printed[model]['enclosed_g'],rtol=1e-13)
    selections=data('selected_age')
    assert max(abs(number(z,'accumulated_fraction')-number(z,'phase_mean'))
               for z in selections if z['level']=='17' and number(z,'age')==100)<.003
    out=dict(velocity_vs_orbits=gamma_err,halo_count=count_err,finite_shell_max_combined_se=max(distances),
             flux_max_combined_se=max(flux_z),inner_coefficient_ratio=inner,outer_coefficient_ratio=outer,
             refined_outer_bin_combined_se=local_z,physical_at_L_and_TL=printed)
    (OUT/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':audit()

"""Rebuild release metadata for the reviewed reference products."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sidm.capture import capture_source
from sidm.phase2.bb_scattering import benchmark

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src/sidm"
RUNS = json.loads((ROOT/"configs/runs.json").read_text())
TAGS = {r["tag"]:r for r in RUNS["runs"]}
PRODUCERS = {
 "microscopic":{"run_validation":"checks finite_region mc_table monte_carlo quadrature speed_threshold",
                "refine_quadrature":"angular_convergence quadrature_table"},
 "occupation":{"validate":"dos_monte_carlo finite_time gain orbit_ode phase_average radial_quadrature summary"},
 "derivation":{"experiments":"profiles enclosed density_convergence totals ideal collision residence residence_convergence physical_cases slopes",
               "finite_age":"finite_shells finite_convergence backward_checks physical_exact physical_shells",
               "check_flux":"flux","compare_three":"three_methods","audit_full":"full_audit",
               "finite_projection":"finite_projection outer_cutoff","independent_checks":"focusing thresholds dos_volume local_slopes finite_slopes ode_steps physical_years",
               "make_figures":"finite_mean_ratio injection_grid","phase_kernel":"phase_kernel accumulated_kernel","raw_collision":"raw_local raw_orbits",
               "selected_age":"selected_age outer_bin_check","spectrum_check":"injection_energy one_orbit","verify_results":"verification"},
 "phase2":{"collision_rates":"physical_systems radial_times","transition_kernel":"kernel_moments kernel_crossings window_correction",
           "validation":"balance_cells balance_channels bb_spectrum local_forward local_quadrature orbit_checks pair_moments projected_moments strong_operator validation"},
 "phase3":{"analyze":"history powerlaw_fits validity regional_summary mc_comparison short_radial first_passage A_maps B_maps C_maps",
           "benchmarks":"balance_raw source_benchmark ejection_benchmark target_identity_A target_identity_B column_checks observable_convergence projection_checks",
           "cross_checks":"open_source_cells open_source strong_BB orbit_quadrature free_flows_C recent_phase",
           "flux_check":"flux_reconstruction","integrated_budgets":"cumulative_budgets","limits":"physical_crossings external_supply",
           "local_boundary":"critical_radius critical_profiles","loss_flight":"actual_loss_flight_C","physical":"density_equality_C physical_systems physical_ages physical_profiles projected_profiles S2_annulus_bench",
           "stability":"linear_stability flagged_feedback","validation":"independent_audit"}}

PARAMS = ("tag","model","system","case","kernel","level","ne","nj","order","radial_order","angle_order","replicates","power","T","age_Gyr","cross","cross_cm2_g","s_kms","rho_GeV_cm3","M_Msun","a","e","R_AU","L_AU","window","quantity","index")
STAGE_UNITS = {
 "microscopic":"s, n_infty, sigma_chi units in capture integrals; unit suffixes in physical columns",
 "occupation":"GM=1, signed mechanical energy, j in orbital units; age and period as labeled",
 "derivation":"Kepler GM=L0=Q0=1 for geometry; GM=s=n_infty=sigma_chi=L0=1 for raw scattering. Physical columns use their header units.",
 "phase2":"GM=s=n_infty=sigma_chi=1; waterbag benchmarks use v_escape=n_b=sigma_chi=1. BU in tau_s^-1, BB pair kernel in sigma_chi*s/r_h^3.",
 "phase3":"R=r/r_h, x=E/s^2, T=t/tau_s, j/(r_h*s), N*=N/(n_infty*r_h^3); energy unit rho_infty*r_h^3*s^2; physical suffixes specify CGS, pc, Msun or Gyr."}
SCHEDULES = {
 "microscopic":"deterministic quadrature or PCG64 SeedSequence([5172026,speed_index,rep]); 12 × 200000 pairs per speed in MC",
 "occupation":"deterministic quadrature/ODE or SeedSequence([6172026,batch]); 12 × 100000 for DOS",
 "derivation":"deterministic rules; finite-age stream [18062026,stream,rep] or raw-scattering stream [394101,stream,rep] for randomized outputs; orders and levels in generating function and table",
 "phase2":"deterministic rules or scrambled Sobol seeded by SeedSequence([631704,stream,replicate]); kernel levels 13,15,17; independent forward data and its orders listed in table",
 "phase3":"derived from per-tag seeds in configs/runs.json. Additional independent streams are fixed in the listed generator."}
FIELD_RULES = {"N":"bound count N*","Nder":"dN*/dT","Ndeep":"number at x>1","Nweak":"number at x<=1",
 "Df":"sum(abs(dN_i/dT))/N*","Drho":"volume-integrated absolute density derivative / N*","DE":"relative absolute binding derivative",
 "R_true":"pointwise zero of actual BU yield","R_meanE":"pointwise zero under full-bath proxy","T_equal":"first interpolated equality of local bound and unbound densities",
 "R_meanE1":"shell-based interpolated mean-energy crossing","beta":"1 - tangential second moment/(2 radial second moment)",
 "alpha":"local density slope magnitude","NoutsideW":"bound population physically outside collision window","Nwithin1":"bound population inside r_h",
 "meanE":"mean positive binding x","E_remap":"retained grid binding derivative minus continuous event ledger",
 "R":"radius in the stated length units","T":"age in collision times for III; orbital scale as specified in I",
 "seed":"RNG seed","se":"standard error of independent replicate means","roots":"number of detected zero crossings",
 "H":"thermal cell population in III; apocenter cutoff where used in I","u":"normalized squared angular coordinate",
 "nu":"in a III trajectory, free density / n_infty","source":"analytic filled-bath seed control","orad":"residence-shell population by cell for unit h",
 "geo":"local projection matrix for number, radial and tangential second moments and binding","rates":"time × collision channel × ledger metric",
 "incidence":"bound-target collision frequency in inverse tau_s","deep":"cell mask at x>1","vol":"shell volume / r_h^3",
 "hs":"time × orbit cell occupation relative to the thermal basis","r":"radius, in the normalization of this file","re":"shell radial edges",
 "xe":"energy bin edges x","ue":"scaled angular bin edges","times":"saved ages","volume":"cell phase measure",
 "moments":"density, radial speed-square, tangential speed-square and binding density","shellN":"cell-residence-weighted population in each radial shell",
 "metadata":"model, grid and seed plus run diagnostics; seconds is wall time","labels":"event-channel order","metrics":"ledger-column order",
 "estimate":"measured estimator for named case and index","reference":"analytic or independently integrated comparator; text identifiers select a run in scans",
 "net_actual":"actual-bath BU number production per volume in n_infty/tau_s","net_if_full_bath":"corresponding filled-bath rate",
 "rate":"integrated event or density production in file normalization","level":"sampling log2 or quadrature order as identified by generator",
 "binding":"summed positive binding in III; event ledger tracks bound-side gain","dN":"cellwise derivative of scaled counts","number_defect":"bound number derivative minus signed event and boundary ledger",
 "energy_remap":"difference between grid binding derivative and event binding ledger","meanJ2":"thermal cell mean of squared angular momentum",
 "period":"cell mean radial period in r_h/s","p_over_kappa":"per-orbit incidence divided by kappa","deepBindingChange":"net binding change on x>1 side",
 "weakBindingChange":"net binding change on x<=1 side","bin_integrals":"daughter yields integrated over energy and angular-momentum bin",
 "bin_se":"standard error of corresponding daughter-bin yield","energy_edges":"daughter positive binding bin edges","j_edges":"daughter specific angular momentum bin edges"}
def module_for(stage,name):
    if stage=="phase3" and name in TAGS:return "run_models"
    if stage=="phase3" and name.startswith("particles_"):return "monte_carlo_solver"
    if stage=="phase2" and name.startswith("kernel_") and name not in ("kernel_moments","kernel_crossings"):return "transition_kernel"
    return next(m for m,names in PRODUCERS[stage].items() if name in names.split())

def compact(values):
    uniq=list(dict.fromkeys(values))
    if len(uniq)<=30:return uniq
    try:
        series=np.array(uniq,float);return {"minimum":float(np.nanmin(series)),"maximum":float(np.nanmax(series)),"distinct":len(uniq)}
    except ValueError:return {"distinct":len(uniq),"location":"file rows"}

def register(p):
    path=p.relative_to(ROOT).as_posix()
    base={"path":path,"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    if p.parent.name=="benchmarks":
        base.update(phase="I–III",model="analytic limits" if p.stem=="analytic" else "all production configurations",
                    physical_parameters="see quantity definitions and configs/runs.json",
                    numerical_parameters="closed forms" if p.stem=="analytic" else "full production comparison; rtol=2e-9, atol=5e-11",
                    random_seed="deterministic summary",variables=list(json.loads(p.read_text())),
                    units="dimensionless benchmark values; reproduction deltas in each original field's units",
                    generators=["scripts/register_data.py","src/sidm/capture.py","src/sidm/phase2/bb_scattering.py"] if p.stem=="analytic" else ["scripts/compare_run.py"])
        return base
    stage={"capture":"microscopic"}.get(p.parent.name,p.parent.name)
    mod=module_for(stage,p.stem)
    cfg=TAGS.get(p.stem)
    base.update(phase="III" if stage=="phase3" else "II" if stage=="phase2" else "I",
                model=cfg["model"] if cfg else ("run tags/boundaries in selectors or generator" if stage=="phase3" else "Kepler and filled Maxwell bath"),
                physical_parameters=RUNS["geometry"][cfg["model"]] if cfg else ("configs/physical.json and configs/runs.json for physical and boundary rows" if stage=="phase3" else "see file selectors and producing functions for finite-window and physical parameters"),
                numerical_parameters=cfg if cfg else SCHEDULES[stage],random_seed=cfg["seed"] if cfg else SCHEDULES[stage],
                generators=[f"src/sidm/{stage}/{mod}.py"],units=STAGE_UNITS[stage])
    if stage=="phase3" and p.stem.startswith("particles_"):
        base["random_seed"]="2026+119*rep (+2341 in fine), rep=0..7"
    if stage=="phase3" and p.stem=="balance_raw":base["random_seed"]=92734
    if stage=="phase3" and p.stem.startswith("open_source"):base["random_seed"]="7112+rep, rep=0..7"
    if stage=="phase3" and p.stem=="independent_audit":base["random_seed"]="20261201+rep for forward tests"
    if stage=="phase3" and p.stem=="flux_reconstruction":base["random_seed"]=[192,271,374,499,581,643]
    if p.suffix==".csv":
        with p.open() as f:
            reader=csv.DictReader(f);rows=list(reader);base["variables"]=reader.fieldnames
        base["rows"]=len(rows)
        base["selectors"]={k:compact([r[k] for r in rows]) for k in PARAMS if k in base["variables"]}
    elif p.suffix==".npz":
        with np.load(p,allow_pickle=False) as z:
            base["variables"]={k:{"shape":z[k].shape,"dtype":str(z[k].dtype)} for k in z.files}
            for k in ("parent","window","dt","particle_weight","shells","labels","metrics"):
                if k in z.files:
                    raw=z[k].tolist()
                    base.setdefault("selectors",{})[k]=[str(v) if isinstance(v,float) and not np.isfinite(v) else v for v in raw] if isinstance(raw,list) else raw
    elif p.suffix==".json":base["variables"]=list(json.loads(p.read_text()))
    else:base["variables"]=(["a","analytic","angle_640","relative_error"] if p.stem=="quadrature_table" else ["a","mean","se","relative_percent","z_score"])
    return base

def main():
    mean_speed, pair_rate, evaporation, fraction, escaped_energy, _ = benchmark()
    analytic = {
        "units": "n_infty=s=sigma_chi=GM=1; waterbag uses n_b=sigma_chi=v_escape=1",
        "source": capture_source(), "critical_x": 1, "full_source_slope": -1.5,
        "shell_inner_mixed_slope": -.5, "shell_outer_mixed_slope": -4,
        "relative_speed": mean_speed, "pair_rate": pair_rate,
        "evaporation_rate": evaporation, "event_probability": fraction,
        "escaped_specific_energy": escaped_energy,
    }
    (ROOT/"data/benchmarks/analytic.json").write_text(json.dumps(analytic, indent=2)+"\n")
    files=[register(p) for sub in ("benchmarks","reference_results") for p in sorted((ROOT/"data"/sub).rglob("*")) if p.is_file()]
    metadata={"version":"0.3.0","checksum_algorithm":"sha256","units_and_variable_dictionary":"data/README.md",
              "physical_notation":"docs/notation.md","field_definitions":FIELD_RULES,"files":files}
    (ROOT/"data/manifest.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(f"registered {len(files)} data products")
if __name__=="__main__":
    main()

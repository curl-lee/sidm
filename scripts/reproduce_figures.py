"""Replot the synthesis figures from the archived registered measurements."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sidm.collision_rates import self_capture_rate, ejection_rate, net_yield

ROOT = Path(__file__).resolve().parents[1]
COL = ["#185885", "#b55228", "#197966", "#754c83"]
def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))
def field(rows, key):
    return np.asarray([float(r[key]) for r in rows])
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data/reference_results")
    p.add_argument("--output",type=Path,default=Path("runs/overview"))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"mathtext.fontset":"stix",
        "axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":11,"legend.fontsize":8.5,
        "axes.prop_cycle":plt.cycler(color=COL),"pdf.fonttype":42,"legend.frameon":False})
    long=args.data/"phase3"
    def figure():
        return plt.subplots(1,2,figsize=(9.0,3.35),layout="constrained")
    def save(fig,name):
        for ext in ("pdf","png"):
            fig.savefig(args.output/(name+"."+ext),dpi=155)
        plt.close(fig)
    hist=rows(long/"history.csv")
    snap={}
    for m in "ABC":
        with np.load(long/(m+"_main.npz")) as z:
            snap[m]={k:z[k] for k in ("r","nu","hs","moments","times","xe","ue","H","rates","labels")}
    fig,(a,b)=figure()
    x=np.linspace(0,3,240)
    for name,fn,i in (("capture",self_capture_rate,0),("ejection",ejection_rate,2),("net yield",net_yield,4)):
        line,=a.plot(x,fn(x),label=name)
        q=[r for r in rows(args.data/"phase2/local_quadrature.csv") if r["level"]=="96" and r["index"]==str(i) and r["case"].startswith("bu_")]
        a.scatter([float(r["case"].split("_")[1]) for r in q],field(q,"estimate"),color=line.get_color(),s=13)
    a.axhline(0,color=".65",lw=.8);a.axvline(1,color=".65",ls=":",lw=.8)
    a.set(xlabel=r"Binding energy $x=E/s^2$",ylabel=r"Rate per target $\nu\,\tau_s$");a.legend()
    q=[r for r in rows(args.data/"phase2/local_quadrature.csv") if r["case"]=="bb" and r["index"] in ("3","4")]
    for k,name,v in [("3","event fraction",1/3),("4",r"$\langle U_{\rm esc}\rangle/v_{\rm esc}^2$",1/9)]:
        z=[r for r in q if r["index"]==k]
        b.plot(field(z,"level"),np.maximum(abs(field(z,"estimate")-v),1e-16),"o-",label=name)
    b.set(yscale="log",xlabel="Quadrature order",ylabel="Absolute error");b.legend()
    save(fig,"collision_rates")
    fig,(a,b)=figure()
    for tag in ["A_main","B_main","C_main","D035","D070"]:
        q=[r for r in hist if r["tag"]==tag and float(r["T"])>=.01]
        a.loglog(field(q,"T"),field(q,"N"),label=tag.replace("_main",""),ls="--" if tag.startswith("D") else "-")
    a.set(xlabel=r"Age $T=t/\tau_s$",ylabel=r"Bound number $N_*$");a.legend(ncol=2)
    for tag in ("B_main","B_match025","B_cut006","B_match0016"):
        q=[r for r in hist if r["tag"]==tag and float(r["T"])>=1]
        with np.load(long/(tag+".npz")) as d:
            val=d["xe"][0]
        b.semilogx(field(q,"T"),field(q,"N"),label=f"{val:.6g}")
    b.set(xlabel=r"Age $T$",ylabel=r"Transparent orbits $N_*$");b.legend(title=r"$x_{\min}$")
    save(fig,"mass_history")
    fig,(a,b)=figure()
    for ax,m in [(a,"B"),(b,"C")]:
        z=snap[m];h=z["hs"][-1].reshape(len(z["xe"])-1,-1).T
        im=ax.pcolormesh(z["xe"],z["ue"],np.ma.masked_less_equal(h,0),norm=LogNorm(.003,1.2),cmap="viridis",rasterized=True)
        ax.set(title="Model "+m+r", $T=100$",xlabel=r"Binding energy $x$",ylabel=r"Angular cell coordinate $u$")
        if m=="B":ax.set_xscale("log")
    fig.colorbar(im,ax=[a,b],label=r"Occupation $h=\bar f_b/f_{\rm eq}$")
    save(fig,"occupation")
    fig,(a,b)=figure()
    for ax,m in [(a,"B"),(b,"C")]:
        z=snap[m]
        for t in (.1,1,10,100):
            y=z["moments"][np.flatnonzero(z["times"]==t)[0],:,0]
            ok=y>0;ax.loglog(z["r"][ok],y[ok],label=f"{t:g}")
        ax.loglog(z["r"],z["nu"],":",color=".4",label="free bath")
        ax.axvspan(.35,2,color=COL[0],alpha=.07)
        ax.set(title="Model "+m,xlabel=r"Radius $R=r/r_h$",ylabel=r"Density $n/n_\infty$");ax.legend(ncol=2,title="Age T")
    save(fig,"density_profiles")
    fig,(a,b)=figure()
    reg=rows(long/"regional_summary.csv");crit=rows(long/"critical_profiles.csv")
    for t in (.1,1.,10.,100.):
        q=[r for r in reg if r["model"]=="C" and float(r["T"])==t and .35<float(r["R"])<2]
        a.semilogx(field(q,"R"),field(q,"nuBB")/field(q,"nuBU"),label=f"{t:g}")
    a.axhline(1,ls=":",lw=1,color=".45");a.set(xlabel=r"Radius $R$ in collision window",ylabel=r"Incidence ratio $\nu_{bb}/\nu_{bu}$");a.legend(title="C, age T")
    for m in "BC":
        q=[r for r in crit if r["model"]==m and float(r["T"])==100]
        b.semilogx(field(q,"R"),field(q,"net_actual"),label=m)
    b.axhline(0,lw=.8,color=".45");b.set(xlabel=r"Radius $R$",ylabel="Local signed BU production");b.legend(title=r"$T=100$")
    save(fig,"dynamical_regions")
    fig,(a,b)=figure()
    prof=rows(args.data/"phase1/derivation/profiles.csv")
    for tag in ("shell","short","halo1"):
        q=[r for r in prof if r["model"]==tag and float(r["rate"])>0]
        a.loglog(field(q,"r"),field(q,"rate"),label=tag)
    q=[r for r in prof if r["model"]=="shell"]
    a.loglog(field(q,"r"),field(q,"ideal"),":",color=".35",label="full source")
    a.set(xlabel=r"Radius $r/L_0$",ylabel=r"Mixed source $\dot n_b$ (field units)");a.legend()
    for m in "ABC":
        q=[r for r in hist if r["tag"]==m+"_main" and float(r["T"])>=.01]
        b.loglog(field(q,"T"),field(q,"Ndeep")/field(q,"N"),label=m)
    b.set(xlabel="Age T",ylabel=r"Number fraction at $x>1$");b.legend()
    save(fig,"seed_and_deep")
    fig,(a,b)=figure();z=snap["C"];ix=z["times"]>=.1;t=z["times"][ix]
    for i,text in enumerate(z["labels"]):
        a.plot(t,z["rates"][ix,i,0],label=str(text))
    a.set(xscale="log",xlabel="Age T",ylabel="C event rate");a.legend(ncol=2)
    for k,label in [(1,"central loss"),(2,"outer loss")]:
        b.plot(t,z["rates"][ix,:,k].sum(1),label=label)
    gain=z["rates"][ix,:,0]@np.array([1,-1,0,1,-1,0])
    b.plot(t,gain,label="collision yield",ls="--")
    b.set(xscale="log",xlabel="Age T",ylabel=r"Bound-number rate $\mathrm{d}N_*/\mathrm{d}T$");b.legend()
    save(fig,"open_budget")
if __name__ == "__main__":
    main()

"""Run new orbit-average trajectories in a separate output directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--model", choices=list("ABCD"), help="limit quick or standard to one model")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or (args.mode == "full" and args.model):
        parser.error("positive jobs required; full runs the complete scan")
    directory = args.output.resolve()/"phase3"
    (directory/"data").mkdir(parents=True, exist_ok=True)
    (directory/"figures").mkdir(exist_ok=True)
    env = dict(os.environ, SIDM_OUTPUT_DIR=str(directory.parent), SIDM_CONFIG_DIR=str(ROOT/"configs"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               MPLCONFIGDIR=str(directory/"mpl"))
    def run(name, *options):
        subprocess.run([sys.executable, "-m", "sidm.phase3."+name, *map(str,options)], env=env, check=True)
    def model_run(row):
        opts = []
        for key in ("seed","xmin","inner","core"):
            if key in row:
                opts.extend(["--"+key,row[key]])
        if row.get("extras"):
            opts.append("--extras")
        if row.get("losscone") is False:
            opts.append("--isotropic-bath")
        run("run_models",row["model"],row["tag"],row["ne"],row["nj"],row["level"],*opts)
    rows = json.loads((ROOT/"configs/runs.json").read_text())["runs"]
    if args.mode == "quick":
        rows = [dict(model=m,tag=m+"_quick",ne=8,nj=3,level=14,core=.35,seed=3041)
                for m in ([args.model] if args.model else ["C"])]
    elif args.mode == "standard":
        selected = {"A_main","B_main","C_main","D035","D070"}
        rows = [r for r in rows if r["tag"] in selected and (not args.model or r["model"] == args.model)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(model_run, rows))
    if args.mode == "full":
        run("validation")
        for m in "AB":
            run("monte_carlo_solver",m)
        for name in ("benchmarks","analyze","cross_checks","physical","local_boundary","loss_flight",
                     "flux_check","stability","integrated_budgets","limits","stored_kernels","visualization"):
            run(name)
if __name__ == "__main__":
    main()

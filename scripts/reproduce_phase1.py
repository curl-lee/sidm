"""Recompute source and finite-window transport, writing outside the references."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from sidm.capture import capture_source
from sidm.derivation.radial import velocity_rate, transfer_rate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick","standard","full"], default="quick")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    checks = []
    for r in (.01,.25,2.):
        local = velocity_rate(r,.02,1.,order=24)
        kernel = transfer_rate(r,.02,1.,order=32)
        checks.append(dict(r=r, velocity_integral=float(local), birth_kernel=float(kernel)))
        if abs(local/kernel-1) > .003:
            raise ArithmeticError("independent profile integrals disagree")
    (root/"phase1_quick.json").write_text(json.dumps(dict(Q0=capture_source(), profiles=checks),indent=2)+"\n")
    print(root/"phase1_quick.json")
    if args.mode == "quick":
        return
    steps = {"derivation": ["experiments","spectrum_check","finite_age","selected_age","check_flux","raw_collision",
                             "independent_checks","phase_kernel","finite_projection","compare_three",
                             "verify_results","audit_full","make_figures","review_figures"]}
    if args.mode == "full":
        steps.update(microscopic=["run_validation","refine_quadrature","make_figures"],
                     occupation=["validate","make_figures"],
                     density=["experiments","spectrum_check","finite_age","selected_age","check_flux","verify_results","make_figures"])
    for stage, modules in steps.items():
        for sub in ("results","figures"):
            (root/stage/sub).mkdir(parents=True,exist_ok=True)
        env = dict(os.environ,SIDM_OUTPUT_DIR=str(root),MPLCONFIGDIR=str(root/"mpl"))
        for module in modules:
            subprocess.run([sys.executable,"-m",f"sidm.{stage}.{module}"],env=env,check=True)
if __name__ == "__main__":
    main()

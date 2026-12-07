"""Check local collision integrals or regenerate the complete Phase II calculation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from sidm.phase2 import bb_scattering as bb, bu_scattering as bu

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","standard","full"],default="quick")
    parser.add_argument("--output",type=Path,default=Path("runs"))
    args = parser.parse_args()
    root=args.output.resolve()
    for name in ("data","figures"):
        (root/"phase2"/name).mkdir(parents=True,exist_ok=True)
    order=32 if args.mode=="quick" else 96
    measured=bb.quadrature(order)
    np.testing.assert_allclose(measured[:6],bb.benchmark(),rtol=1e-4)
    np.testing.assert_allclose(bu.quadrature(1.,2.,order),bu.rates(1.,2.),atol=1e-5)
    (root/"phase2"/"local_checks.json").write_text(json.dumps(dict(order=order,waterbag=measured.tolist()),indent=2)+"\n")
    print("event-weighted evaporation probability",measured[3])
    if args.mode != "quick":
        env=dict(os.environ,SIDM_OUTPUT_DIR=str(root),MPLCONFIGDIR=str(root/"mpl"))
        for module in ("validation","make_figures"):
            subprocess.run([sys.executable,"-m","sidm.phase2."+module],env=env,check=True)
if __name__ == "__main__":
    main()

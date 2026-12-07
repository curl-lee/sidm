# Reproducing the research

Run from the checkout with Python ≥3.11. Editable installation and the regression suite use `python -m pip install -e ".[test]"` and `python -m pytest -q`. The integration run used Python 3.14.5, NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.11.2. Reference products remain in data/reference_results. A computation writes under the chosen `--output` directory. Reusing an output directory replaces products of that run.

| Stage | Quick | Standard | Full |
|---|---|---|---|
| I | Uniform seed and two independent shell integrals | Mature finite-window calculation, all 17 manuscript figures | Also the microscopic, orbit-occupation and earlier density studies, with their published sampling |
| II | 32-point BU and BB quadratures | 96-point control and complete kernel and validation suite | Same published Phase II production settings as standard; this stage has one research configuration |
| III | C by default, 8 × 3, 2¹⁴ QMC points through T=100 | A/B/C primary grids plus both published D runs, or one selected model | All 22 run tags, four independent particle ensembles, 35 science tables, three sparse caches and 19 figures |

```sh
python scripts/reproduce_phase1.py --mode full --output runs
python scripts/reproduce_phase2.py --mode full --output runs
python scripts/reproduce_phase3.py --mode full --jobs 2 --output runs
python scripts/compare_run.py --output runs
python scripts/reproduce_figures.py --output runs/overview
python scripts/validate_all.py
```

Use `--mode quick` for a smoke run. For example, `python scripts/reproduce_phase3.py --mode standard --model C` recomputes the primary C trajectory with all diagnostic branches. The full B weak-edge runs include 2²³ proposals; they retain the true energy edge. The finite age and particle sample size are part of the reference. Parallel jobs run independent model processes and increase peak memory. The published rates, grids and RNG schedules are listed in [run configurations](../configs/runs.json) and the [manifest](../data/manifest.json). Use the full checkout when running archive workflows. Core Python functions also work outside the repository. The external physical-scenario file can be selected with `SIDM_CONFIG_DIR`.

With XeLaTeX, BibTeX, ctex, Fandol, the listed TeX packages and placeins installed, rebuild the synthesis with `sh scripts/build_report.sh` and the six historical sources with `python scripts/build_stage_reports.py`. The latter outputs to `runs/reports`, preserving the original PDFs. The four-page supplied note is PDF-only. The synthesis uses figures/overview/*.pdf. The plotting entry point can reconstruct these from the registered numerical archive with `--output figures/overview`. Original source trees and staged resources are mapped in the [inventory](FILE_INVENTORY.md). [Release verification](validation.md)

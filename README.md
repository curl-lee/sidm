# SIDM capture and collisional evolution

[中文](README_zh.md)

A collision between two unbound dark matter particles can leave one on a bound orbit. The notes follow capture into orbital phase space, build the collision operator for subsequent scattering, and use it to predict radial density and mass. The four PDFs are in Chinese.

| Stage | Research notes |
|---|---|
| Phase 1 | [Initial capture, orbit injection and density growth](reports/phase1/SIDM_initial_capture.pdf) |
| Phase 2 | [Self-capture, ejection, evaporation and the orbit-averaged equation](reports/phase2/SIDM_collisional_evolution.pdf) |
| Phase 3 | [Long-term nonlinear evolution, density and mass](reports/phase3/SIDM_long_term_evolution.pdf) |
| Supplementary | [Derivations, computational methods and validation](reports/supplementary/SIDM_supplementary_notes.pdf) |

[Historical reports and sources](reports/reference/README.md) · [Notation](docs/notation.md)

Phase 2 derives the six collision channels from relative flux and scattering angles, then projects their gains and losses onto orbits. Phase 3 integrates those kernels over an energy and angular-momentum grid and follows the mass, density and boundary flows. [Theory](docs/theory.md) · [Numerical checks](docs/validation.md)

## Results

In a filled Maxwell bath the net bound-number yield per target changes sign at $E=s^2$. Angular momentum and boundary losses determine what happens next. At $T=100$ the reflecting box A has thermalized, the transparent model B still accumulates weakly bound orbits, and open model C maintains $N_*=39.45$ through continuous injection and loss. The mass unit is $\rho_\infty r_h^3$. [Results and model parameters](docs/results.md)

![Mass history by boundary condition](figures/overview/mass_history.png)

![Energy and angular momentum occupation](figures/overview/occupation.png)

![Bound and free radial density](figures/overview/density_profiles.png)

## Run and reproduce

From the repository root with Python 3.11 or later, run

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/reproduce_phase3.py --mode quick --model C
python scripts/validate_all.py
```

For all three production runs, dependencies and PDF builds, see the [reproduction guide](docs/reproducibility.md). The potential and external bath are prescribed. The weak-binding cutoff, young orbital phases and physical loss boundaries limit mass predictions. This is ongoing research. License selection remains with the rights holder. [Validation](docs/validation.md) · [Roadmap](ROADMAP.md)

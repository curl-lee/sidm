# SIDM Gravitational Capture and Collisional Evolution

An orbit-resolved kinetic framework for the formation and evolution of self-interacting dark matter minihalos in central gravitational potentials.

[中文](README_zh.md) · [Unified research report, in Chinese](reports/SIDM_unified_research.pdf) · [Numerical results](docs/results.md) · [Reproduce the calculation](docs/reproducibility.md)

## Project overview

A pair of initially unbound particles can scatter in a central potential and leave one particle on a bound orbit. This project calculates where these particles are injected, which orbits they occupy, and how subsequent collisions and escape determine the enclosed mass. The three stages share the same classical, elastic, equal-mass scattering law.

```mermaid
flowchart TD
 A[Unbound Maxwell bath] --> B[Elastic two-body scattering]
 B --> C[Gravitational capture] --> D[Phase-space injection]
 D --> E[Orbital transport] --> F[Secondary collisions]
 F --> G[Orbit-averaged Boltzmann equation] --> H[Long-term occupation]
 H --> I[Density and mass profiles] --> J[Astrophysical scaling]
```

## Key results

- In a filled isotropic Maxwell bath with constant cross section, the source per bound velocity volume is $Q_0=n_\infty^2\sigma_\chi/(\pi^2s^2)$. An all-space seed gives $n_b\propto t r^{-3/2}$. A transparent finite source shell instead has phase-mixed inner and outer growth slopes of −1/2 and −4.
- For one bound target in the filled bath, net bound-number production changes sign at $E=s^2$. Self-capture, ejection and evaporation change the number. Exchange and internal scattering transport energy and angular momentum. One third of collisions evaporate a particle for the initial uniform bound velocity ball.
- At $T=100$, the reflecting box A reaches $N_*=60.495$. Transparent B has $N_*=368.820$ for $x_{\min}=0.004$ and continues growing. Absorbing C reaches $39.454$ with continuing throughput; 4.85% of particles have $E>s^2$. C crosses 95% of its final mass by $T=8.69$ and meets all three stationarity tests from $T=20$. Its fixed sink geometry determines these values. Plummer boxes D provide an extended-potential equilibrium control. [Conditions and data](docs/results.md)

## Research gallery

![Target capture, ejection and the event-weighted evaporation integral](figures/overview/collision_rates.png)

![Mass histories and weak-binding cutoff dependence](figures/overview/mass_history.png)

![Energy and angular-momentum occupation in B and C](figures/overview/occupation.png)

![Density histories inside and outside the scattering shell](figures/overview/density_profiles.png)

![Competition between collision channels and the signed production boundary](figures/overview/dynamical_regions.png)

## Installation and quick start

Python 3.11 or newer. Run from the checkout. The quick C trajectory uses 8 × 3 cells and 2¹⁴ proposals.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
python examples/initial_capture.py
python scripts/reproduce_phase3.py --mode quick --model C
```

```python
from sidm.capture import capture_source
from sidm.collision_rates import self_capture_rate, ejection_rate
from sidm.evolution import evolve_distribution
from sidm.diagnostics import reconstruct_density

print(capture_source(), self_capture_rate(1.), ejection_rate(1.))
state = evolve_distribution("C", [0, .1, 1], ne=8, nj=3, level=14)
density = reconstruct_density(state, [.3, 1.])
```

## Reproducing the results

```sh
python scripts/reproduce_phase1.py --mode quick
python scripts/reproduce_phase2.py --mode quick
python scripts/reproduce_phase3.py --mode standard --model C
python scripts/reproduce_figures.py
python scripts/validate_all.py
sh scripts/build_report.sh
```

The standard C run uses the published 24 × 9 grid and 2²¹ proposals. Phase III full mode recomputes all 22 models, independent particle runs, fine and cutoff scans, diagnostics, operator caches and all 19 stage figures. New numerical products go under `runs/`. The synthesis uses XeLaTeX, BibTeX, ctex and Fandol. [All commands, computational settings and validation status](docs/reproducibility.md)

## Repository and reports

| Directory | Contents |
|---|---|
| [src/sidm](src/sidm) · [examples](examples) | Public API, independent integrals, solver, particle method and runnable examples |
| [configs](configs) · [scripts](scripts) | Boundary and physical inputs, commands for each stage |
| [data](data) · [figures](figures) | Registered benchmarks, trajectories, scientific tables and figures |
| [tests](tests) · [workflow](.github/workflows/tests.yml) | Physics regression suite and continuous validation |
| [docs](docs) · [reports](reports) | Symbol table, theory audit, original manuscripts and synthesis |

The historical report sequence comprises [initial capture](reports/phase1/capture/initial_capture.pdf), [orbital occupation](reports/phase1/occupation/orbital_occupation.pdf), [radial density](reports/phase1/density/capture_density.pdf), [full derivation](reports/phase1/derivation/SIDM_capture_density_full_derivation.pdf), [collision kinetics](reports/phase2/SIDM_collisional_evolution.pdf) and [long-term evolution](reports/phase3/SIDM_long_term_evolution.pdf). [Unified source](reports/unified/main.tex) · [Theory](docs/theory.md) · [Numerics](docs/numerical_methods.md) · [Verification](docs/validation.md)

## Status and limitations

Ongoing research, version 0.3.0, without formal peer review. The reservoir and potential are prescribed. Young or weakly bound orbits may retain their phases. The density slopes depend on boundary conditions. Physical mass and lensing estimates require checking self-gravity and the actual target geometry. The author has not selected a public distribution license. [Limitations](docs/limitations.md) · [Roadmap](ROADMAP.md)

The two-free-particle source, solar self-capture and steady conduction cusps have distinct antecedents. [Ebadi & Tanin](https://arxiv.org/abs/2507.11601) · [Zentner](https://doi.org/10.1103/PhysRevD.80.063501) · [Shapiro & Paschalidis](https://doi.org/10.1103/PhysRevD.89.023506) · [Literature guide](docs/literature.md)

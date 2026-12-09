# Figure provenance

Each stage directory contains calculated vector figures. The active Phase 2 branching diagram was redrawn from its analytic probability curves to label the horizontal axis $-B$. The archived PDFs preserve the historical illustration. Figure numbers and captions in the corresponding [historical report](../reports/reference/README.md) identify individual panels. The scripts below write the same names when the full pipeline is run in dependency order. Both the inputs and intermediate run configuration are registered in the [data manifest](../data/manifest.json).

| Figure directory | Number | Drawing program and inputs |
|---|---:|---|
| [I · microscopic](../figures/phase1/capture) | 10 | [Microscopic plots](../src/sidm/microscopic/make_figures.py), analytical functions, quadrature, native regenerated MC clouds and histograms |
| [I · occupation](../figures/phase1/occupation) | 10 | [Occupation plots](../src/sidm/occupation/make_figures.py) and [reference tables](../data/reference_results/phase1/occupation) |
| [I · density](../figures/phase1/density) | 10 | [Density plots](../src/sidm/density/make_figures.py) and common tables in the mature derivation archive |
| [I · full derivation](../figures/phase1/derivation) | 17 | [Main ten](../src/sidm/derivation/make_figures.py) and [seven additional checks](../src/sidm/derivation/review_figures.py) using [finite transport data](../data/reference_results/phase1/derivation) |
| [II](../figures/phase2) | 10 | [Collision plots](../src/sidm/phase2/make_figures.py) from [kernels, quadrature and validation](../data/reference_results/phase2) |
| [III](../figures/phase3) | 19 | [Evolution plots](../src/sidm/phase3/visualization.py) from [trajectories and diagnostic tables](../data/reference_results/phase3) |

All [synthesis plots](../figures/overview) share one [plotting script](../scripts/reproduce_figures.py). Each PDF has a matching PNG for browser viewing.

| Synthesis stem | Numerical input |
|---|---|
| collision_rates | phase2/local_quadrature.csv and closed-form BU rates |
| mass_history | phase3/history.csv and B cutoff energy edges |
| occupation | B_main, C_main thermal-relative occupancies at T=100 |
| density_profiles | B_main, C_main radial velocity moments and actual free density |
| dynamical_regions | phase3/regional_summary.csv and critical_profiles.csv |
| seed_and_deep | phase1/derivation/profiles.csv and phase3/history.csv |
| open_budget | C_main six-channel event and boundary-loss arrays |

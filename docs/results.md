# Results with their domains

| Quantity | Result | Evidence |
|---|---:|---|
| A thermal N* at T=100, reflecting 0.5–4 | 60.495202 | [Trajectory](../data/reference_results/phase3/A_main.npz) |
| B N* at T=100, x_min=0.004 | 368.820211; dN*/dT=1.242907 | [Time series](../data/reference_results/phase3/history.csv) |
| B matched cut x_min=0.000015625, same age | 425.157473; dN*/dT=1.807497 | [Trajectory](../data/reference_results/phase3/B_match0016.npz) |
| C flowing steady N* | 39.453867; N*(x>1)=1.912266 | [C trajectory](../data/reference_results/phase3/C_main.npz) |
| C time at 95% of T=100 mass; sustained stationarity | 8.69 and 20 collision times | [Times and parameters](../data/reference_results/phase3/physical_systems.csv) |
| C point-density equality at R=0.3 | T=1.000128 | [Density crossings](../data/reference_results/phase3/density_equality_C.csv) |
| Local BU yield zero at T=100 | B 0.533895, C 0.476574; C mean-energy proxy 0.477355 | [Direct angular integrals](../data/reference_results/phase3/critical_radius.csv) |
| D thermal N* | 60.539706 (b=0.35), 53.331436 (b=0.70) | [Time series](../data/reference_results/phase3/history.csv) |

C's deep fraction is 4.85%. The six late-time event rates, in seed/ejection/exchange/self-capture/evaporation/internal order, are 26.22685, 13.39095, 29.80405, 3.01984, 1.68968, 7.26496. Central and exterior bound losses are 3.26802 and 10.89805. Their sum accounts for the net collision yield. Strict stationarity requires three normalized derivatives below 0.001 at all subsequent saved times, covering at least a further factor two in age. Finite-time convergence of B's cutoff sequence does not establish its infinite-time asymptotic law. [Cumulative budgets](../data/reference_results/phase3/cumulative_budgets.csv) · [Resolution checks](../data/reference_results/phase3/observable_convergence.csv)

At T=100 the C fitted density slope magnitudes are 0.684, 1.871, 2.770 in R ranges 0.05–0.25, 0.42–1.55, 2.4–5.5. Boundaries and local conditions matter. In the illustrative Galactic-center scaling with a fixed bath and C boundaries, the formal total is 57.7 solar masses while only 8.52 solar masses are enclosed within the influence radius. The dense illustrative bath already violates the central-potential approximation. [Slope fits](../data/reference_results/phase3/powerlaw_fits.csv) · [Physical-age table](../data/reference_results/phase3/physical_ages.csv)

For the derivation connecting these trajectory and density diagnostics, see the [long-term evolution notes](../reports/phase3/SIDM_long_term_evolution.pdf).

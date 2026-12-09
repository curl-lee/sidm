# Cross-stage theory audit

| Item | Audit result and independent check |
|---|---|
| Microscopic source | The ejection inverse gives Q₀ after multiplying by the Maxwell continuation. Two final labels cancel the identical incoming pair factor. The direct incoming integral and inverse-gain sampling were rerun. |
| Energy conventions | E>0 denotes bound specific binding. Free particles carry positive mechanical U. The signed-energy archive is explicitly labeled. At self-capture bound binding changes by −U_in; evaporation increases it by U_out. |
| Measure and phase | The radial sign factor yields 16π²j dr/abs(v_r) dE dj, hence 8π²jT_r after radial integration. Numerical orbit and local velocity measures agree within quadrature accuracy; shell weights sum to H. |
| Time vs averaging | Phase averaging uses full periods. Young cohorts retain a phase-dependent front. Local all-space seed density scales as t r⁻³ᐟ². A finite transparent shell has distinct mixed inner and outer powers. |
| Scattering weights | Uniform COM solid angle, relative-speed weighting, unordered UU and BB and a labeled BU pair are required. Direct quadrature reproduces the weighted 1/3 evaporation fraction and escaping energy. |
| Gain and loss | Every bound daughter and parent enters the weak increment. The target yield switches sign at x=1 for a filled bath. Zero-net exchange and internal channels still transport energy and angular momentum. |
| Discrete occupation | h is the ratio to a within-cell thermal basis; N_i=h_i H_i. The angular coordinate is conditional on x. A density per dℓ requires the appropriate cell area. |
| Detailed balance | Reversed quadrature nodes give a per-cell closed-box identity. An unpaired scrambled experiment tests convergence separately. A thermal recovered from hot and empty starts; both D cores have the expected thermal mass. |
| Open conservation | C uses a directional free loss cone and first-hit assignment. The retained number plus boundary losses closes. Finite energy remapping persists and is reported explicitly. C's analytic filled-bath seed is a control; use dN[0] for the retained open source. |
| Domain and gravity | Window residence is distinct from orbit retention and weak-energy truncation. Phase mixing, per-orbit opacity, prompt escape, reservoir supply and central dominance are checked separately. |

The integrator's legacy custom-array initial condition evaluated an array equality in a scalar branch. The release dispatches named and numeric inputs separately and validates the occupancy vector. A new test starts from an explicit thermal array. All published runs used named initial conditions. Recomputed phase III trajectory arrays and physical tables agree with the stored reference. The shared source formula changes floating-point evaluation order for a microscopic quadrature control at roundoff level. No analytic coefficient was adjusted to match a fit. [Quantitative comparison](validation.md)

The phase-specific historical audits preserve the context in which the finite-shell and loss-cone corrections were first made. [Phase I record](audit_phase1.md) · [Phase III record](audit_phase3.md) · [Remaining limitations](limitations.md)

## Manuscript cross-check · 2026-12-09

Equations (8), (21), (26)–(29) and (32)–(39) of the four-page manuscript were checked directly. Its angular threshold is the negative of the archived Phase 2 angular parameter. The current continuation consistently uses the manuscript sign and gives the conversion in Supplement B.1. Positive binding uses the absolute energy measure, the radial probability includes both branches, and the local focused free density is used for density comparisons. No coefficient or stored trajectory changed. The filled-bath source is replaced by the directly integrated retained source when the free loss cone is empty.

## Angular sign, event weights and open losses

Phase 2 figure 2 now labels the horizontal coordinate $-B=(E-U)/(2qV_c)$. At positive coordinate both final particles can bind. At negative coordinate both can escape. The plotted probabilities and archived runs use this ordering. The text follows the event-weighted evaporation integral through its number and energy moments and provides a separate check using the local strong operator. [Corrected vector figure](../figures/phase2/01_bu_branches.pdf)

For open model C the gross source of 26.22685 comprises 20.11489 retained plus 0.70368 central and 5.40828 outer losses upon capture. The full ledger either uses the gross source and all losses, or the retained source and losses in subsequent events. The remaining finite-grid binding-energy residual at T=100 is 0.02191 on the main grid and 0.01311 on the fine grid. [Open-source check](../data/reference_results/phase3/open_source.csv) · [Energy and number histories](../data/reference_results/phase3/history.csv)

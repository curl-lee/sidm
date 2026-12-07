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

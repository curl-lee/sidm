# Validation records

## Physical derivations and research notes · 2026-12-09

The Phase 2 and Phase 3 notes are 15 A4 pages each. The supplement is six pages. Their dominant Chinese body font measures 12 pt in the XeLaTeX PDFs. Layout review includes every rendered page, equation references, the orientation of the self-capture branch in figure 2, and the distinction between energy and angular-momentum marginals.

Independent quadrature of the incoming Maxwell speeds and angles reproduces the mixed collision frequencies. The overlap and reverse-event integrals give $36/35$, $6/35$, the event fraction $1/3$ and mean escape energy $v_{\rm esc}^2/9$. The local strong operator recovers the same evaporation number and energy moments. All five channel combinations for A, B and C were compared to the stored cell populations at $T=100$. The open source partition, late-time number balance, thermal density, density slopes and physical apertures were also checked.

All 34 regression tests and the three quick reproduction commands passed. Direct quick quadrature gives an event-weighted evaporation fraction of 0.3333363. The coarse C run conserves number to within $2.5\times10^{-14}$ in its budget units. The documentation and manifest checks cover 23 Markdown documents, both README galleries, 22 configurations and 142 numerical data checksums. The four-page manuscript and seven reference PDFs retain their original bytes.

## Initial research-note reorganization · 2026-12-09

The four-page manuscript and the seven archived PDFs match their preceding Git blobs byte for byte. All seven reference documents rebuilt from the relocated sources. The continuations in that revision (10 and 12 A4 pages) and the seven-page supplement compiled with XeLaTeX. Each page was rendered for layout review. The new public entry points and manuscript checksum are checked by the repository validator.

The 34 regression tests passed. Values quoted in the notes were checked against stored trajectories and diagnostics, including the open-C number ledger, deep fraction, equality times, radial slopes, and the difference between total, enclosed and projected masses. The 142 numerical data files retain their archived checksums. The production scans below belong to the earlier integration. This documentation change did not rerun them.

## Validation of the 0.3.0 synthesis

All three production entry points were run in full mode in a separate directory with the packaged code. The independent A/B particle comparison, all 22 orbit models including the matched weak-edge scans, every diagnostic, and all three large sparse operators were recomputed. Each of the six historical figure sets was redrawn (76 vector figures). Seven new synthesis figures were generated. The six archival TeX sources were compiled separately. The original archival PDF bytes are preserved. The 12 pages of the new synthesis were rendered and visually inspected. Source links and file checksums are checked by the validation command.

| Status in this integration | Measurement |
|---|---|
| Rerun and passed | 34 test cases exercising source normalization, two independent orbit measures, finite propagation, ejection inverse, waterbag evaporation, momentum and angular momentum, equilibrium, boundaries, budgets, physical scaling and a fresh small evolution |
| Recomputed vs archive | 8 microscopic, 7 occupation, 38 mature finite-shell, 21 collision-kinetic and 66 orbit-evolution tables/arrays. Largest absolute numeric difference in the early microscopic group was 4.19 × 10⁻¹³ or less, due to arithmetic order. The other four groups matched numerically, including the 22 trajectories. Runtime seconds are excluded. |
| Independently checked | The rebuilt A/B/C sparse caches have identical component arrays to the original caches. Scientific conclusions use the same full model parameters. The regenerated 19 late-stage figures derive from these new trajectories. |
| Corrected and tested | An explicitly supplied NumPy array as the integrator's initial occupancy now works and rejects invalid occupancies. Published histories used named starts. |
| Historical evidence only | The four-page typeset note has no editable source available. Provenance, integration and layout records of the original report releases belong to those releases. |
| Open | A/B particle controls extend to T=6. A separate long-time independent open-C particle solver, a physical weak-edge asymptotic, coupled free bath and self-gravity have not been validated. |

A finite C energy-remap residual persists even though the instantaneous particle ledger closes to rounding precision. The computed closed-box equilibrium, projected density and open losses have distinct validation criteria. Current scientific quantities are compared with tolerances of 2 × 10⁻⁹ relative and 5 × 10⁻¹¹ absolute in the reproducible archive comparison, including NaN masks. [Comparison output](../data/benchmarks/reproduction.json) · [Independent physics tests](../tests) · [Reproduction](reproducibility.md)

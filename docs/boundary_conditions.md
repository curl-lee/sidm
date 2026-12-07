# Boundaries and orbit selection

| Model | Collision support in R | Retained flow and free bath | Interpretation |
|---|---|---|---|
| A | 0.5–4 with inner-wall variant 0.35 | Specular inner/outer reflection; both Maxwell branches filled | Finite thermal benchmark |
| B | 0.35–2 | Transparent center, whole Kepler ellipses including exterior flight; filled free bath | Weak-binding accumulation; x_min is a numerical loss |
| C | 0.35–2 | Central absorption at 0.02, outer escape at 8; outgoing free central loss cone empty | Open number/energy throughput; C_iso fills the cone for comparison |
| D | 0–4 | Plummer core b=0.35 or 0.70, regular center, outer reflector at 4 | Extended potential thermal benchmark |

Testing the sign of mechanical energy at a collision answers whether a daughter is gravitationally bound. The next test classifies its orbit. In C a daughter whose orbit crosses both boundaries is assigned to its first hit using its radial velocity sign. Negative-energy losses and outgoing positive-energy partners are recorded in separate columns. In B, crossing the outer edge of the scattering window simply ends collisions until re-entry. The early shell's optional apocenter selection is a distinct experiment. [Geometry and tags](../configs/runs.json) · [Classifier](../src/sidm/phase3/phase_space.py)

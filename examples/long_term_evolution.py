from sidm.diagnostics import reconstruct_density
from sidm.evolution import evolve_distribution

state = evolve_distribution("C", [0, .1, 1], ne=8, nj=3, level=14)
print("N_*", state.cell_numbers.sum(axis=1))
print("n_b/n_infinity at R=0.3, 1", reconstruct_density(state,[.3, 1.]))

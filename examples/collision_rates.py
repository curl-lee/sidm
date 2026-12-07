from sidm.collision_rates import self_capture_rate, ejection_rate, net_yield
from sidm.phase2.bb_scattering import quadrature

for energy in (.01, 1., 2.):
    print(energy, self_capture_rate(energy), ejection_rate(energy), net_yield(energy))
print("event-weighted evaporation", quadrature(32)[3])

from sidm.units import scales, GEV_MASS, SOLAR_MASS, YEAR

sun = scales(SOLAR_MASS, .4*GEV_MASS, 150e5, 1.)
print("collision time [Gyr]", sun.tau_s/(1e9*YEAR))
print("formal C steady mass [M_sun]", 39.4538674*sun.mass_unit_g/SOLAR_MASS)

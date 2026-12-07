import numpy as np
from sidm.capture import capture_source, initial_density
from sidm.derivation.radial import velocity_rate

print("Q0", capture_source())
print("n_b at R=1 and T=0.01", initial_density(np.sqrt(2),.01))
print("finite shell rate per Q0 at r=0.25", velocity_rate(.25,.02,1.))

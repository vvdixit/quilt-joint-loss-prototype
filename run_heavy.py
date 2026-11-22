import numpy as np, time, sys
from latent_modes3 import persistent_latent_term
n, Q = 16, 4
for sigma, m in ((1.0, 6), (1.5, 4), (1.5, 5), (1.0, 7)):
    r = persistent_latent_term(n, m, Q, sigma)
    print(f"sigma={sigma} m={m} Q^m={r['Qm']} chi={r['chi']} time={r['time']:.1f}s P(>=half)={r['ge_half']:.3e}", flush=True)

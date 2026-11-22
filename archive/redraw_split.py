"""Repeat the annually re-drawn latent-mode run (latent_modes2) on the well-posed split-rate model."""
import numpy as np, time
from tn_mps import C_PAIR
from latent_modes2 import latent_model_mpo
n, Q = 20, 4
print(f"n={n}, Q={Q}, annually re-drawn modes, pairwise rate split c/(n-1)", flush=True)
for sigma in (0.1, 0.2):
    for m in (0, 1, 2, 3, 4):
        try:
            t0 = time.time(); r = latent_model_mpo(n, m, Q, sigma, c_pair=C_PAIR / (n - 1))
            print(f"sigma={sigma} m={m} chi_annual={r['chi_annual']} chi_term={r['chi_term']} time={r['time']:.1f}s P(all exh)={r['all_exh']:.3e}", flush=True)
        except AssertionError:
            print(f"sigma={sigma} m={m} rates not positive -> skip", flush=True)

"""Boundary III: random-network contagion at strong coupling (beta = 10), RCM order, two graphs per n."""
import numpy as np
from boundary3 import evolve_steps, exhausted_count, couplings, rcm_order
print("random networks, RCM order, beta = 10; cap 1500", flush=True)
for n in (8, 10, 12):
    for seed in (1, 2):
        psi, info = evolve_steps(n, 10.0, f"randrcm:{seed}", cap=1500)
        if psi is None:
            print(f"  n={n} seed={seed} aborted, intermediate bond > 1500 ({info['time']:.0f} s)", flush=True); continue
        cnt = exhausted_count(psi)
        print(f"  n={n:3d} seed={seed} chi={info['chi']} chi_steps={info['chi_steps']} time={info['time']:.1f}s "
              f"P(>=n/2)={cnt[n//2:].sum():.3e} P(all)={cnt[n]:.3e}", flush=True)

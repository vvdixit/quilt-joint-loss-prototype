"""Idle re-timing of the exact baselines not covered by retime_idle.py (7 Nov 2026), one thread:
conditioning on shock counts at n=5 (one run), generic dense at n=8 (best of three),
extended-lattice Sundt at n=5, K=8 and K=16 (best of three)."""
import time, os
from exact_baselines import cond_all_exhausted, dense_capped
from sundt_extended import sundt_extended
def best(f, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)
print("load average at start:", os.getloadavg(), flush=True)
for K in (8, 16):
    print(f"extended-lattice Sundt n=5 K={K}: {best(lambda: sundt_extended(5, K), 3):.3f}s", flush=True)
print(f"generic dense n=8: {best(lambda: dense_capped(8), 3):.3f}s", flush=True)
print(f"conditioning on shock counts n=5: {best(lambda: cond_all_exhausted(5), 1):.1f}s", flush=True)
print("load average at end:", os.getloadavg(), flush=True)

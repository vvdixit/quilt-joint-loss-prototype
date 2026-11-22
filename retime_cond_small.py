"""Idle re-timing of conditioning on shock counts at n=2..4, best of five, one thread (7 Nov 2026)."""
import time, os
from exact_baselines import cond_all_exhausted
print("load average at start:", os.getloadavg(), flush=True)
for n in (2, 3, 4):
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); cond_all_exhausted(n); ts.append(time.perf_counter() - t0)
    print(f"conditioning on shock counts n={n}: {min(ts):.4f}s", flush=True)

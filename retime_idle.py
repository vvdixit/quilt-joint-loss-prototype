"""Re-time every timing quoted in the papers on an idle machine, one thread, best of five (7 Nov 2026).
 A. exact baselines on the split-rate earthquake chain (bench_final.py): Sundt recursion n=2..9, generic dense n=2..7
 B. MPS earthquake chain, direct exp(3G): cutoff 1e-15 n=2..40 (Paper 1 Table 5.3) and 1e-13 n=5..60 (Section 5.4)
 C. two-peril split-rate MPS, cutoff 1e-13, n=2..12
 D. local shocks (three sliding windows), exact build, n=10..3000, and exact elimination P(>=3) n=100..1000
"""
import time, sys, os
import numpy as np
from bench_final import mps_direct, exhausted_count
from exact_baselines import sundt_capped, dense_capped
from tn_full import build as build2, targets as targets2
from adb_model import SCENARIOS
from local_shocks import build as build_local
def best(f, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)
reps = lambda t: 5 if t < 60 else (3 if t < 300 else 1)
print("load average at start:", os.getloadavg(), flush=True)
print("A. exact baselines, split-rate earthquake chain")
for n in range(2, 10):
    t1 = best(lambda: sundt_capped(n), 1); t = best(lambda: sundt_capped(n), reps(t1)) if reps(t1) > 1 else t1
    line = f"  n={n}: Sundt {t:.4f}s"
    if n <= 7:
        g1 = best(lambda: dense_capped(n), 1); g = best(lambda: dense_capped(n), reps(g1)) if reps(g1) > 1 else g1; line += f"  generic dense {g:.4f}s"
    print(line, flush=True)
print("B. MPS earthquake chain, direct build")
for tol, ns in ((1e-15, (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 30, 40)), (1e-13, (5, 10, 20, 30, 40, 60))):
    for n in ns:
        t1 = best(lambda: exhausted_count(mps_direct(n, tol=tol)), 1)
        t = best(lambda: exhausted_count(mps_direct(n, tol=tol)), reps(t1)) if reps(t1) > 1 else t1
        print(f"  tol={tol:.0e} n={n}: {t:.4f}s bond {mps_direct(n, tol=tol).max_bond}", flush=True)
print("C. two-peril split-rate MPS, cutoff 1e-13")
sc = SCENARIOS["adb-base"]
for n in (2, 4, 6, 8, 10, 12):
    t1 = best(lambda: targets2(build2(n, sc, tol=1e-13), n, sc), 1)
    t = best(lambda: targets2(build2(n, sc, tol=1e-13), n, sc), reps(t1)) if reps(t1) > 1 else t1
    print(f"  n={n}: {t:.4f}s", flush=True)
print("D. local shocks, exact build")
for n in (10, 30, 100, 300, 1000, 3000):
    print(f"  n={n}: build {best(lambda: build_local(n)):.4f}s", flush=True)
print("load average at end:", os.getloadavg(), flush=True)

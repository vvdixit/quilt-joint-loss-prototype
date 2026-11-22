"""India ELT at the calibrated trigger (india_elt.npz, t1 5.25, width 58 bits): conditional Monte Carlo on the multi-unit
counts as the method; reference = one long run (200,000 draws); time for every share within max(tol, USD 0.1m); compares
with the hybrid of india_hybrid.py (N <= 1 wide events exact).  Run: python3 india_condmc_main.py > india_condmc_main.txt"""
import time, numpy as np
from event_set import pools
from elt_condmc import setup, estimate
STEP = 17.5; cpu = time.process_time
d = np.load("india_elt.npz"); vecs, rates, names = d["vecs"], d["rates"], list(d["names"]); A, _, _ = pools(vecs, rates)
sz = (vecs > 0).sum(1); st = setup(A, vecs[sz > 1], rates[sz > 1])
c = cpu(); vR, tvR, AR = estimate(st, 200_000, np.random.default_rng(99)); tR = cpu() - c
hy = np.load("india_hybrid.npz")
print(f"reference (conditional MC, 200,000 draws, {tR:.0f} s): VaR {vR * STEP:.0f}m, TVaR {tvR * STEP:.2f}m; hybrid N<=1: TVaR {float(hy['tv']) * STEP:.2f}m "
      f"({float(hy['tv']) / tvR - 1:+.1%}), allocations {np.min(hy['A'] / AR - 1):+.1%} to {np.max(hy['A'] / AR - 1):+.1%} (units >= USD 1m)", flush=True)
E = []; c = cpu(); M = 4000
for r in range(16): E.append(estimate(st, M, np.random.default_rng(r))[2])
tc = (cpu() - c) / 16; E = np.array(E); err = np.sqrt(((E - AR) ** 2).mean(0)); floor = 0.1 / STEP
for tol in (0.01, 0.03):
    x = (err / np.maximum(tol * AR, floor)).max()
    print(f"conditional MC ({M} draws/run, {tc:.2f} s): every share within max({tol:.0%}, USD 0.1m) ~{tc * x ** 2:.0f} s (reference error ~{1 / np.sqrt(200_000 / M) * 100:.0f}% of a run's RMSE)", flush=True)

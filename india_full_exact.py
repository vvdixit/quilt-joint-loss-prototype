"""India ELT at a higher proxy trigger (india_elt_t6.25.npz): full exact elimination vs plain and conditional simulation
of the table, every unit's allocation within max(1%, USD 0.1m).  Run: python3 india_full_exact.py india_elt_t6.25.npz"""
import sys, os, time, math
import numpy as np
from event_set import pools, CAP, simulate
from chain_order import best_order
from complexity import tw_alloc
from hetero_benchmark import tail_measures, ALPHA
STEP = 17.5; cpu = time.process_time
d = np.load(sys.argv[1]); vecs, rates, names = d["vecs"], d["rates"], list(d["names"]); n = vecs.shape[1]; T = 3.0
A, _, _ = pools(vecs, rates, T=T)
c = cpu(); A.shocks, w = best_order(A, tries=5, random_above=30); ts = cpu() - c
c = cpu(); p, wt, info = tw_alloc(A, order="minfill", chunk="auto"); te = cpu() - c
v, tv, Al = tail_measures(p, wt); o = np.argsort(-Al)
print(f"t1 {float(d['t1']):.2f}: {len(vecs)} vectors; width {info['width']:.1f} bits; exact {ts + te:.2f} s (search {ts:.2f}); VaR {v * STEP:.0f}m, TVaR {tv * STEP:.2f}m; "
      f"units with allocation >= USD 1m: {(Al * STEP >= 1).sum()}; largest: " + ", ".join(f"{names[i]} {Al[i] * STEP:.1f}" for i in o[:6]), flush=True)
rng = np.random.default_rng(11); R, N = 8, 400_000; ests = []; c = cpu()
for r in range(R):
    X = simulate(vecs, rates, T, N, rng); L = X.sum(1); s = np.sort(L); vv = s[int(math.ceil(ALPHA * N)) - 1]
    tail = L > vv; at = L == vv; need = (1 - ALPHA) * N - tail.sum(); fr = need / max(at.sum(), 1)
    ests.append((X[tail].sum(0) + fr * X[at].sum(0)) / ((1 - ALPHA) * N))
tsim = (cpu() - c) / R; E = np.array(ests); err = np.sqrt(((E - Al) ** 2).mean(0)); floor = 0.1 / STEP
for tol in (0.01, 0.03, 0.10):
    x = (err / np.maximum(tol * Al, floor)).max(); print(f"  plain simulation, every share within max({tol:.0%}, USD 0.1m): ~{tsim * x ** 2:.0f} s (vs exact {ts + te:.1f} s)", flush=True)
# engineered baseline: conditional Monte Carlo on the multi-unit counts, stratified on their number
from elt_condmc import setup, estimate
sz = (vecs > 0).sum(1); own_only = sz == 1
c = cpu(); st = setup(A, vecs[~own_only], rates[~own_only]); tset = cpu() - c
for M in (2000,):
    rng = np.random.default_rng(5); E = []; c = cpu()
    for r in range(16): E.append(estimate(st, M, rng)[2])
    tc = (cpu() - c) / 16; E = np.array(E); err = np.sqrt(((E - Al) ** 2).mean(0))
    for tol in (0.01, 0.003, 0.001):
        x = (err / np.maximum(tol * Al, floor)).max()
        print(f"  conditional MC on multi-unit counts (stratified, {M} draws/run {tc:.2f} s + setup {tset:.2f} s): every share within max({tol:.1%}, USD 0.1m) ~{tset + tc * x ** 2:.1f} s (vs exact {ts + te:.1f} s)", flush=True)

"""Philippines typhoon pool (phl_elt[_all].npz from phl_typhoon.py): widths (chain best order, ELT tree), the exact pass,
conditional simulation on the multi-unit storm counts (stratified, elt_condmc.py) and plain simulation of the table; every
unit's TVaR99.5 allocation (annual term, cap 2 steps of USD 10m) within max(tol, USD 0.1m).
Run: python3 phl_analysis.py phl_elt.npz > phl_analysis.txt"""
import sys, time, math
import numpy as np
from event_model import EventPool
from chain_order import best_order
from complexity import tw_alloc
from hetero_benchmark import tail_measures, ALPHA
from elt_condmc import setup, estimate
STEP, CAP, T = 10.0, 2, 1.0; cpu = time.process_time
d = np.load(sys.argv[1]); vecs, rates, names = d["vecs"], d["rates"], list(d["names"]); n = vecs.shape[1]
own = np.zeros(n); own_law = np.zeros((n, CAP)); sh = []
for v, r in zip(vecs, rates):
    S = list(np.nonzero(v)[0])
    if len(S) == 1: own[S[0]] += r; own_law[S[0], v[S[0]] - 1] += r
    else: sh.append(dict(S=S, mu=float(r), sev={i: np.eye(CAP)[v[i] - 1] for i in S}))
law = [w / w.sum() if w.sum() > 0 else np.eye(CAP)[0] for w in own_law]
A = EventPool([CAP] * n, list(own), law, sh, t=T)
sz = (vecs > 0).sum(1)
c = cpu()
if "nowidth" in sys.argv: w = {"as built": float("nan"), "skipped": 99.0}
else: A.shocks, w = best_order(A, tries=0 if "notries" in sys.argv else 10, random_above=24)
ts = cpu() - c
print(f"{n} units; {len(vecs)} vectors ({len(sh)} multi-unit, footprint sizes median {int(np.median(sz))}, max {sz.max()}); "
      f"paying storms {rates.sum():.3f}/yr, multi-unit {rates[sz > 1].sum():.3f}/yr; width as listed {w['as built']:.1f}, best {min(w.values()):.1f} bits ({min(w, key=w.get)}), search {ts:.1f} s", flush=True)
try:
    if "notries" in sys.argv or "nowidth" in sys.argv: raise RuntimeError("skipped for this size")
    from elt_tree import ELTTree
    _, tb = ELTTree(A).plan(); print(f"  ELT tree (plan order) width {tb:.1f} bits", flush=True)
except Exception as e: print("  tree:", e)
floor = 0.1 / STEP
def sims(Al, label):
    S = setup(A, vecs[sz > 1], rates[sz > 1]); E = []; c = cpu(); M = 4000
    for r in range(16): E.append(estimate(S, M, np.random.default_rng(r))[2])
    tc = (cpu() - c) / 16; err = np.sqrt(((np.array(E) - Al) ** 2).mean(0))
    from event_set import simulate as _sim
    rng = np.random.default_rng(11); R, N = 8, 400_000; P = []; c = cpu()
    for r in range(R):
        lam = rates.sum() * T; K = rng.poisson(lam, N); ev = rng.choice(len(rates), size=int(K.sum()), p=rates / rates.sum())
        path = np.repeat(np.arange(N), K); X = np.zeros((N, n), np.int32); np.add.at(X, path, vecs[ev]); X = np.minimum(X, CAP); L = X.sum(1); vv = np.sort(L)[int(math.ceil(ALPHA * N)) - 1]
        tail = L > vv; at = L == vv; fr = ((1 - ALPHA) * N - tail.sum()) / max(at.sum(), 1)
        P.append((X[tail].sum(0) + fr * X[at].sum(0)) / ((1 - ALPHA) * N))
    tp = (cpu() - c) / R; errp = np.sqrt(((np.array(P) - Al) ** 2).mean(0))
    for tol in (0.01, 0.03, 0.10):
        xc = (err / np.maximum(tol * Al, floor)).max(); xp = (errp / np.maximum(tol * Al, floor)).max()
        xc9 = np.quantile(err / np.maximum(tol * Al, floor), 0.9)
        print(f"  every share within max({tol:.0%}, USD 0.1m): conditional simulation ~{tc * xc ** 2:.1f} s (90th-pct unit {tc * xc9 ** 2:.1f} s), plain ~{tp * xp ** 2:.1f} s  [{label}]", flush=True)
if min(w.values()) <= 26 and "nowidth" not in sys.argv:
    c = cpu(); p, wt, info = tw_alloc(A, order="minfill", chunk="auto"); te = cpu() - c
    v, tv, Al = tail_measures(p, wt); o = np.argsort(-Al)
    print(f"  exact pass {te:.2f} s + search {ts:.2f} s = {te + ts:.2f} s; VaR {v * STEP:.0f}m, TVaR {tv * STEP:.1f}m (pool cover {n * CAP * STEP:.0f}m); "
          f"largest allocations: " + ", ".join(f"{names[i]} {Al[i] * STEP:.1f}" for i in o[:6]), flush=True)
    sims(Al, f"exact {te + ts:.2f} s")
else:
    S = setup(A, vecs[sz > 1], rates[sz > 1]); vR, tvR, AR = estimate(S, 200_000, np.random.default_rng(99))
    print(f"  too wide for exact; reference by conditional simulation (200,000 draws): TVaR {tvR * STEP:.1f}m", flush=True); sims(AR, "reference sampled")

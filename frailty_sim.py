"""Plain simulation under gamma frailty (frailty.py's model): one S ~ Gamma(T k, 1/k) per simulated term, all rates x S.
Every share within max(1%, USD 0.1m): simulation time vs exact (Q = 16 quadrature).  Also the Poisson case for reference.
Run: OMP_NUM_THREADS=1 python3 frailty_sim.py > frailty_sim.txt"""
import time, math
import numpy as np
from hetero_benchmark import tail_measures, ALPHA
from allocation_benchmark2 import make
from chain_order import best_representation
from frailty import mixed, term_pool
from complexity import tw_alloc
from allocation_benchmark3_summary import FLOOR, UNIT
cpu = time.process_time

def sim(pool, N, rng, k=None, T=3.0):
    S = np.full(N, T) if k is None else rng.gamma(T * k, 1.0 / k, N); n = pool.n; cnt = np.empty((N, n), np.int32)
    for i in range(n): cnt[:, i] = rng.poisson(S * pool.own[i])
    for Sh, mu in pool.shocks:
        kk = rng.poisson(S * mu)
        for i in Sh: cnt[:, i] += kk
    X = np.zeros((N, n), np.int32)
    for i in range(n):
        cdf = np.cumsum(pool.sev[i]); c = pool.caps[i]; tot = np.zeros(N, np.int32)
        for j in range(int(cnt[:, i].max())):
            m = cnt[:, i] > j; tot[m] += np.searchsorted(cdf, rng.random(int(m.sum())) * cdf[-1]) + 1
        X[:, i] = np.minimum(tot, c)
    Li = X * np.asarray(pool.unit); L = Li.sum(1); v = int(np.sort(L)[int(math.ceil(ALPHA * N)) - 1])
    above, at = L > v, L == v; Fv = np.mean(L <= v); pv = np.mean(at)
    return (Li[above].sum(0) / N + (Fv - ALPHA) / pv * Li[at].sum(0) / N) / (1 - ALPHA)

for geo, st, size, seed in (("coast", "strong", "100", 100), ("coast", "weak", "100", 100)):
    pool = make(geo, st, size, seed); obj, kind, _ = best_representation(pool); pool.shocks = obj.shocks if kind == "chain" else pool.shocks
    for k in (None, 4.0, 1.0):
        c = cpu()
        if k is None: p, w, _ = tw_alloc(term_pool(pool, 3.0), order="minfill", chunk="auto")
        else: p, w = mixed(pool, k, 16)
        te = cpu() - c; A = tail_measures(p, w)[2]
        rng = np.random.default_rng(3); R, N = 12, 100_000; E = []; c = cpu()
        for _ in range(R): E.append(sim(pool, N, rng, k))
        ts = (cpu() - c) / R; err = np.sqrt(((np.array(E) - A) ** 2).mean(0))
        x = (err / np.maximum(0.01 * A, FLOOR / UNIT)).max(); tsim = ts * x ** 2
        lab = "Poisson" if k is None else f"frailty CV {1 / math.sqrt(k):.1f}"
        print(f"{geo} {st} {size}, {lab}: exact {te:.1f} s ({'1 pass' if k is None else 'Q = 16'}); plain simulation every share 1% ~{tsim:.0f} s "
              f"(draws {N * x ** 2:.2e}); ratio {tsim / te:.1f}", flush=True)

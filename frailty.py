"""
Overdispersed event frequencies (15 Nov 2026): every rate in year y is multiplied by a frailty Theta_y ~ Gamma(k, 1/k)
(mean 1, CV 1/sqrt(k)), independent across years, so annual counts are negative binomial and years with many events
cluster (a standard catastrophe frequency model).  Given the frailties the term's counts are Poisson with rate
lambda * S, S = sum_y Theta_y ~ Gamma(T k, 1/k), so the term pool given S is the paper's pool with term length S.  The
loss law and allocation weights are therefore a one-dimensional mixture over S of exact passes; generalized
Gauss-Laguerre quadrature with Q nodes integrates it.  Weights mix linearly, so TVaR and allocations follow from the mixed
(p, w).  Convergence is measured against Q = 64.  Also reported: the effect of overdispersion on TVaR and allocations.
Run: OMP_NUM_THREADS=1 python3 frailty.py > frailty.txt
"""
import time, math
import numpy as np
from scipy.special import roots_genlaguerre
from complexity import Pool, tw_alloc
from hetero_benchmark import tail_measures
from allocation_benchmark2 import make
from chain_order import best_representation
cpu = time.process_time

def term_pool(pool, S):
    return Pool(pool.caps, pool.own, pool.sev, pool.shocks, t=S, unit=pool.unit)

def mixed(pool, k, Q, T=3.0, kind_obj=None):
    x, wq = roots_genlaguerre(Q, T * k - 1); wq = wq / wq.sum(); S = x / k     # S ~ Gamma(T k, scale 1/k)
    P = W = None
    for s, a in zip(S, wq):
        q = term_pool(pool, s); obj = q if kind_obj is None else kind_obj(q)
        p, w, _ = tw_alloc(obj, order="minfill", chunk="auto")
        if P is None: P, W = a * p, a * w
        else: P, W = P + a * p, W + a * w
    return P, W

if __name__ == "__main__":
    for geo, st, size, seed in (("coast", "strong", "100", 100), ("coast", "weak", "100", 100), ("india", "strong", "36", 1)):
        pool = make(geo, st, size, seed); obj, kind, _ = best_representation(pool)
        wrap = None if kind == "chain" else (lambda q, o=obj: type(o)(q, o.leaves))
        if kind == "chain": pool.shocks = obj.shocks
        c = cpu(); p0, w0, _ = tw_alloc(term_pool(pool, 3.0) if wrap is None else wrap(term_pool(pool, 3.0)), order="minfill", chunk="auto"); t1 = cpu() - c
        v0, tv0, A0 = tail_measures(p0, w0)
        print(f"{geo} {st} {size}: Poisson frequencies: TVaR {tv0 * 10:.1f}m, one pass {t1:.2f} s", flush=True)
        for k in (4.0, 1.0):
            ref = tail_measures(*mixed(pool, k, 64, kind_obj=wrap))
            line = []
            for Q in (4, 8, 16, 32):
                c = cpu(); v, tv, A = tail_measures(*mixed(pool, k, Q, kind_obj=wrap)); tq = cpu() - c
                line.append(f"Q={Q} {tq:.1f} s: TVaR {tv / ref[1] - 1:+.1e}, worst share {np.max(np.abs(A / ref[2] - 1)):.1e}")
            dA = ref[2] / A0 - 1
            print(f"  frailty CV {1 / math.sqrt(k):.1f}: TVaR {ref[1] * 10:.1f}m ({ref[1] / tv0 - 1:+.1%} vs Poisson), VaR {ref[0] * 10:.0f}m vs {v0 * 10:.0f}m; "
                  f"allocations {dA.min():+.1%} to {dA.max():+.1%} (median {np.median(dA):+.1%}); quadrature error vs Q=64: " + "; ".join(line), flush=True)

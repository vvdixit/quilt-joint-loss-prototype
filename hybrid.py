"""
Exact elimination beyond bounded width: condition on a few long-range shocks, eliminate the rest exactly.

A pool whose shocks are mostly local but include a few long-range 'teleconnection' shocks has large width: each long-range
shock links distant regions.  Given the event counts k_C of the long-range shocks C, the rest of the pool is a bounded-width
pool whose regions start from the levels the long-range events put them at, so one forward-backward pass (tw_alloc)
gives its loss pmf and allocation weights exactly.  The long-range counts are Poisson; enumerating every count vector with
at most K events in total gives the conditional results with their exact Poisson weights, and the residual mass
r_K = P(more than K long-range events) is known.  Bounds: the loss pmf is exact up to mass r_K, and each region's TVaR
allocation weight sum is off by at most r_K * (region's maximum payout) / (1 - alpha).
(The idea is cutset conditioning, truncated by order: Pearl 1988; Horvitz, Suermondt & Cooper 1989.)
"""
import itertools, math, time
import numpy as np
from complexity import Pool, tw_alloc, plan

def compositions(t, parts):
    if parts == 1:
        yield (t,); return
    for i in range(t + 1):
        for rest in compositions(t - i, parts - 1): yield (i,) + rest

def hybrid_alloc(pool, cut, K, order="minfill", chunk="auto", reorder=False):
    """cut: indices of the conditioned shocks.  Returns p, w (weights E[L_i 1{L=s}] restricted to <= K events), residual
    mass r_K, number of distinct conditional passes, time.  The bounds are one-sided: with F accumulated from below (as
    tail_measures does), 0 <= A_i - A_i^K <= r_K * (region's maximum payout) / (1 - alpha), and the VaR v satisfies
    min{s : F_K(s) + r_K >= alpha} <= v <= v_K (proof in the paper, Appendix D)."""
    t0 = time.perf_counter()
    local = Pool(pool.caps, pool.own, pool.sev, [sh for e, sh in enumerate(pool.shocks) if e not in set(cut)],
                 t=pool.t, unit=pool.unit)
    if reorder:                                                 # list the local shocks in the best chain order (chain_order.py)
        from chain_order import reorder as _reorder; _reorder(local)
    lam = [pool.t * pool.shocks[e][1] for e in cut]; hits = [pool.shocks[e][0] for e in cut]
    Ms = [np.linalg.matrix_power(pool.M(i), 1) for i in range(pool.n)]
    cache, total = {}, 0.0; p = w = None
    for t in range(K + 1):
        for kv in compositions(t, len(cut)):
            wt = math.prod(math.exp(-l) * l ** k / math.factorial(k) for l, k in zip(lam, kv)); total += wt
            shift = [0] * pool.n
            for k, S in zip(kv, hits):
                for i in S: shift[i] += k
            key = tuple(min(s, c) for s, c in zip(shift, pool.caps))
            cache[key] = cache.get(key, 0.0) + wt
    plan = {}
    for key, wt in cache.items():
        init = []
        for i, k in enumerate(key):
            e0 = np.zeros(pool.caps[i] + 1); e0[0] = 1; init.append(np.linalg.matrix_power(Ms[i], k) @ e0)
        local.init = init; pk, wk, _ = tw_alloc(local, order=order, chunk=chunk, plan=plan)
        p = wt * pk if p is None else p + wt * pk; w = wt * wk if w is None else w + wt * wk
    return p, w, 1.0 - total, len(cache), time.perf_counter() - t0

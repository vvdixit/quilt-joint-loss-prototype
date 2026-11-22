"""
Section 4.x: pools with a few long-range 'teleconnection' shocks.  Strong-dependence coast pools (coast_pool_strong) plus
L shocks linking random pairs of regions at least n/3 apart (rate 0.1 x the smaller region's rate x lognormal(0, 0.3));
own rates reduced so every region keeps its rate.  Targets: TVaR99.5 and every region's TVaR allocation.
 full    exact elimination of the whole pool (width from plan(); run only if <= 2^24 table entries)
 hybrid  exact elimination given the long-range counts, all count vectors with <= K long-range events (hybrid.py)
 strat   conditional Monte Carlo on all shock counts, stratified on the number of shock events (mc_baselines, kappa 1)
Reference: full exact if run, else hybrid at the largest K.  Usage: python3 hybrid_benchmark.py
"""
import math, time
import numpy as np
from complexity import Pool, tw_alloc, plan
from hetero_benchmark import coast_pool_strong, tail_measures
from hybrid import hybrid_alloc
from mc_baselines import setup, estimate

def tele_pool(n, L, seed):
    base = coast_pool_strong(n, seed=seed); rng = np.random.default_rng(1000 + seed)
    rate = np.array(base.own) + 0.0
    for S, mu in base.shocks:
        for i in S: rate[i] += mu
    tele = []
    while len(tele) < L:
        i, j = sorted(rng.choice(n, 2, replace=False).tolist())
        if j - i >= n // 3: tele.append(([i, j], 0.1 * min(rate[i], rate[j]) * math.exp(rng.normal(0, 0.3))))
    own = np.array(base.own) + 0.0
    for S, mu in tele:
        for i in S: own[i] -= mu
    assert (own > 0).all()
    pool = Pool(base.caps, list(own), base.sev, base.shocks + tele, t=base.t, unit=base.unit)
    return pool, list(range(len(base.shocks), len(pool.shocks)))

if __name__ == "__main__":
    for n, L, Ks in ((30, 4, (2, 3, 5)), (30, 8, (2, 3, 4)), (60, 4, (2, 3, 5))):
        pool, cut = tele_pool(n, L, seed=n + L); entries = plan(pool, "all")
        lam_cut = sum(pool.t * pool.shocks[e][1] for e in cut)
        print(f"\n=== n = {n}, {L} long-range shocks (expected {lam_cut:.3f} long-range events per term); full elimination "
              f"needs a table of {entries:.1e} entries (width {math.log2(entries):.1f} bits, P(all) target) ===", flush=True)
        ref = None
        if entries <= 2 ** 24:
            t0 = time.perf_counter(); p, w, info = tw_alloc(pool); ref = tail_measures(p, w)
            print(f"  full   {time.perf_counter() - t0:8.1f} s  (width {info['width']:.1f} bits with the loss axis)", flush=True)
        res = {}
        for K in Ks:
            p, w, r, nc, dt = hybrid_alloc(pool, cut, K); res[K] = (tail_measures(p, w), r, nc, dt)
        if ref is None: ref = res[max(Ks)][0]
        v0, tv0, A0 = ref; umax = np.array([c * u for c, u in zip(pool.caps, pool.unit)])
        for K in Ks:
            (v, tv, A), r, nc, dt = res[K]
            bound = r * umax / (1 - 0.995)
            print(f"  hybrid K={K}: {dt:7.1f} s, {nc:4d} passes, residual {r:.1e} | TVaR rel. err {tv / tv0 - 1:+.1e}, allocation "
                  f"max rel. err {np.max(np.abs(A / A0 - 1)):.1e} (certified bound, largest share {np.max(bound / np.abs(A0)):.1e})", flush=True)
        st = setup(pool); R = 10
        for N in (10 ** 4, 10 ** 5):
            rng = np.random.default_rng(7); t0 = time.perf_counter(); runs = []
            for _ in range(R):
                (p, w), _ = estimate(st, N, rng, 1.0); runs.append(tail_measures(p, w)[2])
            dt = (time.perf_counter() - t0) / R; A = np.array(runs); rel = np.sqrt(np.mean((A - A0) ** 2, 0)) / np.abs(A0)
            med, p90 = float(np.median(rel)), float(np.quantile(rel, 0.9)); f = lambda x, tgt: dt * (x / tgt) ** 2
            print(f"  strat N={N:>6d}: {dt:6.2f} s/run, rel. RMSE median {med:.3f}, p90 {p90:.3f} | time for 1%: median {f(med, .01):8.1f} s, "
                  f"p90 {f(p90, .01):8.1f} s; for 0.1%: median {f(med, .001):9.1f} s", flush=True)
            if dt > 30: break

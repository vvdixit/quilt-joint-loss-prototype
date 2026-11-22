"""
Section 4.7, redone after review 3 (7 Nov 2026): pools with a few long-range 'teleconnection' shocks (hybrid_benchmark.tele_pool),
min-fill order throughout, full exact elimination wherever its largest table is at most 2^24 entries, the hybrid's observed
error kept apart from its certified bound, and the engineered Monte Carlo of mc_baselines (stratified, and cross-entropy tilted).
 full    tw_alloc of the whole pool, min-fill order, frequency batches sized to the tables (chunk="auto")
 hybrid  exact elimination given the long-range counts, all count vectors with <= K long-range events (hybrid.py), min-fill
 strat   conditional Monte Carlo on all shock counts, stratified on the number of shock events
 ce      the same with a per-shock cross-entropy tilt toward the pool tail (pilot time included)
Reference: full exact if run, else the hybrid at the largest K (certified bound below 1e-6 of every share).
Single-threaded; wall-clock and CPU time.  Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 hybrid_benchmark2.py
"""
import math, time
import numpy as np
from complexity import tw_alloc, plan
from hetero_benchmark import tail_measures
from hybrid import hybrid_alloc
from hybrid_benchmark import tele_pool
from mc_baselines import setup, estimate, ce_tilt

ALPHA = 0.995
clock = lambda: (time.perf_counter(), time.process_time())
since = lambda c: (time.perf_counter() - c[0], time.process_time() - c[1])

if __name__ == "__main__":
    for n, L, Ks in ((30, 4, (2, 3, 4, 5)), (30, 8, (2, 3, 4)), (60, 4, (2, 3, 4, 5))):
        pool, cut = tele_pool(n, L, seed=n + L)
        eg, em = plan(pool, "all", "greedy"), plan(pool, "all", "minfill")
        lam_cut = sum(pool.t * pool.shocks[e][1] for e in cut)
        print(f"\n=== n = {n}, {L} long-range shocks ({lam_cut:.3f} long-range events per term expected); largest table for full "
              f"elimination: greedy {eg:.1e} entries ({math.log2(eg):.1f} bits), min-fill {em:.1e} ({math.log2(em):.1f} bits) ===", flush=True)
        ref = None
        if em <= 2 ** 24:
            c = clock(); p, w, info = tw_alloc(pool, order="minfill", chunk="auto"); dt = since(c); ref = tail_measures(p, w)
            print(f"  full exact  {dt[0]:7.1f} s (cpu {dt[1]:.1f} s), width {info['width']:.1f} bits", flush=True)
        res = {}
        for K in Ks:
            c = clock(); p, w, r, nc, _ = hybrid_alloc(pool, cut, K); res[K] = (tail_measures(p, w), p, r, nc, since(c))
        if ref is None: ref = res[max(Ks)][0]
        v0, tv0, A0 = ref; umax = np.array([c * u for c, u in zip(pool.caps, pool.unit)])
        for K in Ks:
            (v, tv, A), p, r, nc, dt = res[K]
            bound = r * umax / (1 - ALPHA); F = np.cumsum(p); vlo = int(np.searchsorted(F + r, ALPHA - 1e-15))
            err = np.abs(A / A0 - 1); one_sided = bool(np.all(A0 - A >= -1e-12)); inside = bool(np.all(A0 - A <= bound + 1e-12))
            print(f"  hybrid K={K}: {dt[0]:7.1f} s (cpu {dt[1]:.1f} s), {nc:4d} passes, residual {r:.1e} | observed: allocation max rel. err "
                  f"{err.max():.1e}, TVaR rel. err {tv / tv0 - 1:+.1e} | certified bound / share: max {np.max(bound / A0):.1e}, median "
                  f"{np.median(bound / A0):.1e} | VaR bracket [{vlo}, {v}] (exact {v0}) | one-sided {one_sided}, within bound {inside}", flush=True)
        st = setup(pool); R = 24; N = 10 ** 4
        rng = np.random.default_rng(57); c = clock(); mq = ce_tilt(st, 2000, rng); pilot = since(c)
        for name, kw, extra in (("strat", {}, (0.0, 0.0)), ("ce", {"tilt": mq}, pilot)):
            rng = np.random.default_rng(7); c = clock(); runs = []
            for _ in range(R):
                (pp, ww), _ = estimate(st, N, rng, **kw); runs.append(tail_measures(pp, ww)[2])
            dt = since(c); dtw, dtc = dt[0] / R, dt[1] / R; A = np.array(runs); rel = np.sqrt(np.mean((A - A0) ** 2, 0)) / np.abs(A0)
            med, p90 = float(np.median(rel)), float(np.quantile(rel, 0.9)); f = lambda x, tgt: extra[1] + dtc * (x / tgt) ** 2
            print(f"  {name:5s} N={N}: {dtw:6.2f} s/run (cpu {dtc:.2f}), rel. RMSE median {med:.4f}, p90 {p90:.4f} | cpu time for 1%: median "
                  f"{f(med, .01):8.1f} s, p90 {f(p90, .01):8.1f} s; for 0.1%: median {f(med, .001):9.1f} s, p90 {f(p90, .001):9.1f} s", flush=True)

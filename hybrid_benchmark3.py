"""
Section on long-range shocks, redone after review 5 (14 Nov 2026).  As hybrid_benchmark2.py, but every exact route lists
each region's shocks in the best chain order found (chain_order.py), which makes full exact elimination feasible for the
pools of the earlier table (13.6 / 18.9 / 16.4 bits instead of 19.9 / 27.7 / 27.2).  Added: pools with 12 long-range
shocks, where full elimination is wide again (about 26 bits), to find where conditioning pays.  CPU times, one core.
 full    order search + tw_alloc of the whole pool (min-fill), run when the largest table is at most 2^24 entries
 hybrid  exact elimination given the long-range counts (hybrid.hybrid_alloc, reorder=True), all count vectors with <= K events
 strat / ce   conditional Monte Carlo on all shock counts (mc_baselines), 24 replications of 10^4 draws
Reference: full exact if run, else the hybrid at the largest K.
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 hybrid_benchmark3.py > hybrid_benchmark3.txt
"""
import math, time
import numpy as np
from complexity import tw_alloc
from hetero_benchmark import tail_measures
from hybrid import hybrid_alloc
from hybrid_benchmark import tele_pool
from mc_baselines import setup, estimate, ce_tilt
from chain_order import reorder

ALPHA = 0.995; cpu = time.process_time

if __name__ == "__main__":
    for n, L, Ks in ((30, 4, (2, 3, 4)), (30, 8, (2, 3, 4)), (60, 4, (2, 3, 4)), (60, 8, (2, 3, 4)), (30, 12, (2, 3, 4)), (60, 12, (2, 3, 4))):
        try: pool, cut = tele_pool(n, L, seed=n + L)
        except AssertionError: print(f"n={n} L={L}: pool draw infeasible"); continue
        lam_cut = sum(pool.t * pool.shocks[e][1] for e in cut)
        full, _ = tele_pool(n, L, seed=n + L); c = cpu(); w = reorder(full); ts = cpu() - c; bits = min(w.values())
        print(f"\n=== n = {n}, {L} long-range shocks ({lam_cut:.3f} long-range events per term expected); full elimination: listing as built "
              f"{w['as built']:.1f} bits, best listing {bits:.1f} bits ({min(w, key=w.get)}, search {ts:.1f} s) ===", flush=True)
        ref = None
        if bits <= 24:
            c = cpu(); p, wt, info = tw_alloc(full, order="minfill", chunk="auto"); dt = cpu() - c + ts; ref = tail_measures(p, wt)
            print(f"  full exact  {dt:7.2f} s cpu incl. search, width {info['width']:.1f} bits", flush=True)
        res = {}
        for K in Ks:
            c = cpu(); p, wt, r, nc, _ = hybrid_alloc(pool, cut, K, reorder=True); res[K] = (tail_measures(p, wt), p, r, nc, cpu() - c)
        if ref is None: ref = res[max(Ks)][0]
        v0, tv0, A0 = ref; umax = np.array([c_ * u for c_, u in zip(pool.caps, pool.unit)])
        for K in Ks:
            (v, tv, A), p, r, nc, dt = res[K]
            bound = r * umax / (1 - ALPHA); F = np.cumsum(p); vlo = int(np.searchsorted(F + r, ALPHA - 1e-15))
            err = np.abs(A / A0 - 1); one_sided = bool(np.all(A0 - A >= -1e-12)); inside = bool(np.all(A0 - A <= bound + 1e-12))
            print(f"  hybrid K={K}: {dt:7.2f} s cpu, {nc:4d} passes, residual {r:.1e} | observed: allocation max rel. err {err.max():.1e} | "
                  f"certified bound / share: max {np.max(bound / A0):.1e} | VaR bracket [{vlo}, {v}] (exact {v0}) | one-sided {one_sided}, within bound {inside}", flush=True)
        st = setup(pool); R = 24; N = 10 ** 4
        rng = np.random.default_rng(57); c = cpu(); mq = ce_tilt(st, 2000, rng); pilot = cpu() - c
        for name, kw, extra in (("strat", {}, 0.0), ("ce", {"tilt": mq}, pilot)):
            rng = np.random.default_rng(7); c = cpu(); runs = []
            for _ in range(R):
                (pp, ww), _ = estimate(st, N, rng, **kw); runs.append(tail_measures(pp, ww)[2])
            dtc = (cpu() - c) / R; A = np.array(runs); rel = np.sqrt(np.mean((A - A0) ** 2, 0)) / np.abs(A0)
            med, p90 = float(np.median(rel)), float(np.quantile(rel, 0.9)); f = lambda x, tgt: extra + dtc * (x / tgt) ** 2
            print(f"  {name:5s} N={N}: {dtc:.2f} s cpu/run, rel. RMSE median {med:.4f}, p90 {p90:.4f} | cpu for 1%: median {f(med, .01):8.1f} s, "
                  f"p90 {f(p90, .01):8.1f} s; for 0.1%: median {f(med, .001):9.1f} s, p90 {f(p90, .001):9.1f} s", flush=True)

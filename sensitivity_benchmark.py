"""
Section 4.2, comparing dependence assumptions: every region's change in TVaR99.5 allocation when all shock rates rise by
10%, with own rates lowered so every region keeps its annual event rate.  Exact: two exact passes (tw_alloc, min-fill,
chunk "auto").  Simulation: the conditional estimators of mc_baselines on both pools with common random numbers in their strongest form:
the perturbed pool is estimated from the very same shock configurations as the base pool (same generator state, same
sampling means), reweighted by the likelihood ratio, so only the weights and the exact conditional laws differ; and, for
contrast, independently.  The cross-entropy tilt is fitted on the base pool.
Targets for the change D_i = A_i(perturbed) - A_i(base):
 median  the median region's |D_i| to 10% relative RMSE
 all     every region's D_i within max(10% of |D_i|, USD 0.1m) RMSE
Time = CPU per pair of runs x (RMSE / tolerance)^2 (+ pilot), from R replications.  Pools: the first pool of each
allocation_benchmark2 cell for coast 100 and the 6 x 6 grid, weak and strong.  Single-threaded.
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 sensitivity_benchmark.py
"""
import time
import numpy as np
from complexity import Pool, tw_alloc
from hetero_benchmark import tail_measures
from mc_baselines import setup, estimate, ce_tilt
from allocation_benchmark2 import make

UNIT, FLOOR, BUMP = 10.0, 0.1, 1.10
cpu = time.process_time
import sys
REORDER = "reorder" in sys.argv                                   # 14 Nov 2026: python3 sensitivity_benchmark.py reorder > sensitivity_benchmark3.txt
if REORDER: from chain_order import reorder

def bumped(pool, f=BUMP):
    own = np.array(pool.own, float)
    for S, mu in pool.shocks: own[list(S)] -= (f - 1) * mu
    assert (own > 0).all()
    return Pool(pool.caps, list(own), pool.sev, [(S, f * mu) for S, mu in pool.shocks], t=pool.t, unit=pool.unit)

if __name__ == "__main__":
    for geometry, strength, size, seed in (("coast", "weak", "100", 100), ("coast", "strong", "100", 100),
                                           ("grid", "weak", "6x6", 1), ("grid", "strong", "6x6", 1)):
        p0 = make(geometry, strength, size, seed); c = cpu()
        if REORDER: reorder(p0)                                   # best chain order (chain_order.py); search time counted
        p1 = bumped(p0)
        a, b, _ = tw_alloc(p0, order="minfill", chunk="auto"); A0 = tail_measures(a, b)[2]
        a, b, _ = tw_alloc(p1, order="minfill", chunk="auto"); A1 = tail_measures(a, b)[2]; t_ex = cpu() - c
        D = A1 - A0; tol = np.maximum(0.10 * np.abs(D), FLOOR / UNIT); med = float(np.median(np.abs(D)))
        print(f"\n=== {geometry} {strength} {size}: shock rates x{BUMP}; exact two passes {t_ex:.2f} s cpu; change in TVaR "
              f"{(A1.sum() - A0.sum()) * UNIT:+.1f}m; |change| per region median {med * UNIT:.3f}m, largest {np.abs(D).max() * UNIT:.2f}m, "
              f"{np.mean(np.abs(D) * UNIT < FLOOR):.0%} of regions below the USD {FLOOR}m floor ===", flush=True)
        s0, s1 = setup(p0), setup(p1); R, N = 24, 10 ** 4
        c = cpu(); mq0 = ce_tilt(s0, 2000, np.random.default_rng(57)); pilot = cpu() - c; 
        for name, k0, extra in (("strat", {"tilt": s0["mus"]}, 0.0), ("is2", {"tilt": 2.0 * s0["mus"]}, 0.0), ("ce", {"tilt": mq0}, pilot)):
            for crn in (True, False):
                k1 = k0 if crn else {"tilt": k0["tilt"] * (s1["mus"] / s0["mus"])}      # same draws reweighted, or own draws
                c = cpu(); diffs = []
                for r in range(R):
                    (q, w), _ = estimate(s0, N, np.random.default_rng(1000 + r), **k0)
                    (q1, w1), _ = estimate(s1, N, np.random.default_rng((1000 + r) if crn else (5000 + r)), **k1)
                    diffs.append(tail_measures(q1, w1)[2] - tail_measures(q, w)[2])
                dt = (cpu() - c) / R; E = np.array(diffs); rmse = np.sqrt(np.mean((E - D) ** 2, 0))
                t_med = extra + dt * (np.median(rmse) / (0.10 * med)) ** 2; t_all = extra + dt * np.max(rmse / tol) ** 2
                print(f"  {name:5s} {'common' if crn else 'indep.'} N={N}: {dt:.3f} s cpu per pair | RMSE of the change: median "
                      f"{np.median(rmse) * UNIT:.4f}m | time for the median change to 10%: {t_med:9.1f} s; every change within "
                      f"max(10%, USD {FLOOR}m): {t_all:9.1f} s | exact {t_ex:.2f} s", flush=True)

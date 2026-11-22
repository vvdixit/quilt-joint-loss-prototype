"""
Section 4.2: exact elimination against Monte Carlo for the TVaR (Euler) allocation of heterogeneous multi-region pools.

Pools (hetero_benchmark.py): regions along a coast or river, caps 2-4 steps, 1-5 units of USD 10m per step, a shock for
every pair and every triple of neighbours.  'weak': shocks carry a median 28% of a region's annual rate; 'strong': about
55% (coast_pool_strong).  Three-year term; targets VaR and TVaR at 99.5% and every region's TVaR allocation, atom split.

Methods, all on one core:
 exact   tw_alloc: loss pmf and every allocation weight in one forward-backward elimination pass
 plain   event simulation of own and shock events and severities (hetero_benchmark.mc_estimates)
 strat   conditional Monte Carlo on the shock counts, stratified on the number of shock events (mc_baselines, kappa 1)
 is      the same with importance sampling on the number of shock events (kappa 2)
Error measures over R replications: relative RMSE of each region's allocation; reported for the median region and the
90th-percentile region, and the largest RMSE as a share of total TVaR.  Time to a target accuracy = (time per run) x
(RMSE / target)^2 from the largest sample size run.
Usage: python3 allocation_benchmark.py weak|strong [n ...]
"""
import sys, time
import numpy as np
from hetero_benchmark import coast_pool, coast_pool_strong, shock_share, exact, tail_measures, mc_estimates
from mc_baselines import setup, estimate

def summarise(name, ex, runs, dt, N):
    A = np.array([r[1] for r in runs]); rel = np.sqrt(np.mean((A - ex["A"]) ** 2, 0)) / np.abs(ex["A"])
    cap = float(np.max(np.sqrt(np.mean((A - ex["A"]) ** 2, 0))) / ex["tv"])
    med, p90 = float(np.median(rel)), float(np.quantile(rel, 0.9))
    t = lambda r, target: dt * (r / target) ** 2
    print(f"  {name:5s} N={N:>8d} {dt:7.2f} s/run | rel. RMSE median {med:.3f}, p90 {p90:.3f}, max/TVaR {cap:.1e} | "
          f"time for 1%: median {t(med, .01):9.2f} s, p90 {t(p90, .01):9.2f} s; for 0.1% of TVaR: {t(cap, .001):9.2f} s", flush=True)

if __name__ == "__main__":
    kind = sys.argv[1]; sizes = [int(a) for a in sys.argv[2:]] or [10, 30, 100, 300]
    make = coast_pool if kind == "weak" else coast_pool_strong
    for n in sizes:
        pool = make(n, seed=n); ex = exact(pool); st = setup(pool); R = 20 if n <= 100 else 10
        print(f"\n=== {kind} pool, n = {n}: shocks carry a median {shock_share(pool):.0%} of a region's rate; "
              f"{st['mus'].sum():.2f} shock events per term; {len(pool.shocks)} shocks ===")
        print(f"  exact {ex['time']:.2f} s (width {ex['width']:.1f} bits); VaR99.5 {ex['v'] * 10}m, TVaR99.5 {ex['tv'] * 10:.1f}m; "
              f"allocations {ex['A'].min() * 10:.2f}-{ex['A'].max() * 10:.2f}m", flush=True)
        for N in (10 ** 5, 10 ** 6):
            if N * n > 2 * 10 ** 8: continue
            rng = np.random.default_rng(1000 + n); t0 = time.perf_counter()
            runs = [mc_estimates(pool, N, rng)[1:3] for _ in range(R)]; summarise("plain", ex, runs, (time.perf_counter() - t0) / R, N)
        for name, kappa in (("strat", 1.0), ("is", 2.0)):
            for N in (10 ** 3, 10 ** 4, 10 ** 5):
                rng = np.random.default_rng(23 + n); t0 = time.perf_counter(); runs = []
                for _ in range(R):
                    (p, w), _ = estimate(st, N, rng, kappa); v, tv, A = tail_measures(p, w); runs.append((tv, A))
                dt = (time.perf_counter() - t0) / R; summarise(name, ex, runs, dt, N)
                if dt > 20: break

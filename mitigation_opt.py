"""
A decision that needs every derivative (16 Nov 2026): spend a mitigation budget across regions to minimise the pool's
three-year 99.5% TVaR.  Mitigation in region i cuts its own-event rate by a fraction y_i in [0, 0.5] (e.g. retrofits that
stop moderate events from triggering), at cost c_i y_i with c_i = lambda_i x (expected payout per own event): a budget B =
10% of sum c_i x 0.5.  Objective TVaR(y), constraint sum c_i y_i <= B.  Frank-Wolfe: at each step the linear subproblem is a
fractional knapsack on -dTVaR/dy_i / c_i; step 2/(k+2); 15 steps.
 exact      : dTVaR/dlambda_i for all i from one gradient pass (sensitivity_exact.grad_pass, marginals not held fixed)
 simulation : the same Frank-Wolfe with dTVaR/dlambda_i from the likelihood-ratio (score) estimator of plain simulation,
              N draws per step (N = 2e5 and 1e6), common random numbers not used across steps
 heuristic  : spend the budget on the regions with the largest own expected loss (no model of the tail)
All final TVaRs evaluated exactly.  Run: OMP_NUM_THREADS=1 python3 mitigation_opt.py > mitigation_opt.txt
"""
import math, time, numpy as np
from complexity import Pool, tw_alloc
from hetero_benchmark import tail_measures, ALPHA
from sensitivity_exact import grad_pass, dtvar
from allocation_benchmark2 import make
from chain_order import best_representation
cpu = time.process_time

def pool_with(pool, y):
    return Pool(pool.caps, [l * (1 - yi) for l, yi in zip(pool.own, y)], pool.sev, pool.shocks, t=pool.t, unit=pool.unit)

def exact_tvar(pool, y):
    q = pool_with(pool, y); p, w, _ = tw_alloc(q, order="minfill", chunk="auto"); return tail_measures(p, w)[1]

def exact_grad(pool, y):
    q = pool_with(pool, y); p, w, dpm, dpl, _ = grad_pass(q, marginals_fixed=False); tv = tail_measures(p, w)[1]
    return tv, dtvar(p, dpl)                                           # dTVaR/dlambda_i (loss units)

def sim_grad(pool, y, N, rng):
    q = pool_with(pool, y); n = q.n; t = q.t; own = np.array(q.own); co = np.empty((N, n), np.int32)
    for i in range(n): co[:, i] = rng.poisson(t * own[i], N)
    cnt = co.copy()
    for S, mu in q.shocks:
        k = rng.poisson(t * mu, N)
        for i in S: cnt[:, i] += k
    X = np.zeros((N, n), np.int32)
    for i in range(n):
        cdf = np.cumsum(q.sev[i]); c = q.caps[i]; tot = np.zeros(N, np.int32)
        for j in range(int(cnt[:, i].max())):
            m = cnt[:, i] > j; tot[m] += np.searchsorted(cdf, rng.random(int(m.sum())) * cdf[-1]) + 1
        X[:, i] = np.minimum(tot, c)
    L = (X * np.asarray(q.unit)).sum(1); v = np.sort(L)[int(math.ceil(ALPHA * N)) - 1]; ex = np.maximum(L - v, 0).astype(float)
    score = co / np.maximum(own, 1e-300) - t
    return None, (ex[:, None] * score).mean(0) / (1 - ALPHA)

def frank_wolfe(pool, cost, B, grad, steps=15):
    y = np.zeros(pool.n); hist = []
    for k in range(steps):
        _, g = grad(y); gy = -np.array(pool.own) * g                    # dTVaR/dy_i = -lambda_i dTVaR/dlambda_i
        benefit = -gy / cost; order = np.argsort(-benefit); s = np.zeros(pool.n); left = B
        for i in order:
            if benefit[i] <= 0 or left <= 0: break
            take = min(0.5, left / cost[i]); s[i] = take; left -= take * cost[i]
        y = y + 2.0 / (k + 2) * (s - y)
    return y

if __name__ == "__main__":
    for geo, st, size, seed in (("coast", "strong", "100", 100), ("india", "strong", "36", 1)):
        pool = make(geo, st, size, seed); obj, kind, _ = best_representation(pool)
        if kind == "chain": pool.shocks = obj.shocks
        mean_sev = np.array([np.arange(1, len(s) + 1) @ s for s in pool.sev]) * np.array(pool.unit)
        cost = np.array(pool.own) * mean_sev; B = 0.10 * 0.5 * cost.sum()
        tv0 = exact_tvar(pool, np.zeros(pool.n))
        c = cpu(); ye = frank_wolfe(pool, cost, B, lambda y: exact_grad(pool, y)); te = cpu() - c; tve = exact_tvar(pool, ye)
        # heuristic: largest own expected loss first
        yh = np.zeros(pool.n); left = B
        for i in np.argsort(-cost):
            take = min(0.5, left / cost[i]); yh[i] = take; left -= take * cost[i]
            if left <= 0: break
        tvh = exact_tvar(pool, yh)
        print(f"{geo} {st} {size}: TVaR {tv0 * 10:.1f}m without mitigation; budget {B * 10:.1f}m of expected own loss removed at most", flush=True)
        print(f"  exact gradients, 15 Frank-Wolfe steps: {te:.1f} s, TVaR {tve * 10:.1f}m (-{(1 - tve / tv0):.2%}); regions funded {(ye > 1e-3).sum()}", flush=True)
        print(f"  heuristic (largest own expected loss first): TVaR {tvh * 10:.1f}m (-{(1 - tvh / tv0):.2%})", flush=True)
        for N in (200_000, 1_000_000):
            rng = np.random.default_rng(3); c = cpu(); ys = frank_wolfe(pool, cost, B, lambda y: sim_grad(pool, y, N, rng)); ts = cpu() - c; tvs = exact_tvar(pool, ys)
            print(f"  simulated gradients, N = {N:,} per step: {ts:.1f} s, TVaR {tvs * 10:.1f}m (-{(1 - tvs / tv0):.2%}); share of the exact optimiser's reduction achieved "
                  f"{(tv0 - tvs) / (tv0 - tve):.0%}", flush=True)

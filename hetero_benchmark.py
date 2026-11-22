"""
Heterogeneous multi-region pools: exact elimination over capped shock counts against event simulation (the
event-loss-table Monte Carlo used in practice), on the targets pools are priced and capitalised on.

Pool ("coast"): n regions along a coastline or river.  Region i has its own cap c_i in {2, 3, 4} steps, a loss per
step of u_i units (USD 10m each, u_i in 1..5), an annual event rate L_i = L_K * lognormal(0, 0.5) and a severity law
mixed from the ADB Kyrgyz and Tajik laws and truncated at its cap.  Shocks are local windows: every pair of
neighbours (rate 0.10 * min member rate * lognormal(0, 0.5)) and every triple of consecutive regions (0.05 * ...).
Own rates are reduced so each region keeps its annual rate L_i.  Three-year term.  No two regions are alike, so no
symmetry reduction applies.

Targets: the pool-loss distribution; VaR and TVaR at 99.5%; the TVaR (Euler) allocation to each region, with the
atom at the VaR split so the shares add up; P(>= 3 regions exhausted).
Exact: tw_alloc (one forward-backward elimination pass for the loss pmf and every region's allocation weights) and
tw_solve for P(>= 3 exhausted).
Monte Carlo: R independent replications of N simulated terms (own and shock event counts Poisson, severities iid per
region and event, capped); the same atom-split estimators.  Reported: relative RMSE against the exact values, and
the number of terms that 1% relative RMSE would need (RMSE scales as N^-1/2).
Usage: python3 hetero_benchmark.py [n ...]
"""
import sys, time, math
import numpy as np
from complexity import Pool, tw_solve, tw_alloc
from tn_mps import L_K, lam_K, L_T, lam_T

ALPHA, T = 0.995, 3.0

def coast_pool(n, seed=0):
    rng = np.random.default_rng(seed)
    wK, wT = np.asarray(lam_K) / L_K, np.asarray(lam_T) / L_T
    caps = list(rng.choice([2, 3, 4], n)); unit = list(rng.integers(1, 6, n))
    rate = L_K * np.exp(rng.normal(0, 0.5, n)); sev = []
    for i in range(n):
        a = rng.uniform(); w = a * wK + (1 - a) * wT; c = caps[i]
        sev.append(np.append(w[:c - 1], w[c - 1:].sum()))                 # steps beyond the cap fold into the cap
    shocks = []
    for r, kappa in ((2, 0.10), (3, 0.05)):
        for s in range(n - r + 1):
            S = list(range(s, s + r)); shocks.append((S, kappa * rate[S].min() * math.exp(rng.normal(0, 0.5))))
    own = rate.copy()
    for S, mu in shocks:
        for i in S: own[i] -= mu
    assert (own > 0).all()
    return Pool(caps, list(own), sev, shocks, t=T, unit=unit)

def coast_pool_strong(n, seed=0, share=0.7):
    """the same coast, but the pair and triple window shocks carry about `share` of each region's annual rate
    (hurricane tracks or river floods that hit neighbours together); own rates keep each region's total rate."""
    rng = np.random.default_rng(seed)
    wK, wT = np.asarray(lam_K) / L_K, np.asarray(lam_T) / L_T
    caps = list(rng.choice([2, 3, 4], n)); unit = list(rng.integers(1, 6, n))
    rate = L_K * np.exp(rng.normal(0, 0.5, n)); sev = []
    for i in range(n):
        a = rng.uniform(); w = a * wK + (1 - a) * wT; c = caps[i]
        sev.append(np.append(w[:c - 1], w[c - 1:].sum()))
    shocks = []
    for r in (2, 3):
        for s in range(n - r + 1):
            S = list(range(s, s + r)); shocks.append([S, share / 5 * rate[S].min() * math.exp(rng.normal(0, 0.3))])
    load = np.zeros(n)
    for S, mu in shocks:
        for i in S: load[i] += mu
    scale = np.minimum(1.0, 0.9 * rate / np.maximum(load, 1e-300))           # keep at least 10% own rate
    for sh in shocks: sh[1] *= scale[sh[0]].min()
    own = rate.copy()
    for S, mu in shocks:
        for i in S: own[i] -= mu
    assert (own > 0).all()
    return Pool(caps, list(own), sev, [(S, mu) for S, mu in shocks], t=T, unit=unit)

def shock_share(pool):
    """median over regions of the share of its annual event rate carried by shared shocks."""
    load = np.zeros(pool.n)
    for S, mu in pool.shocks:
        for i in S: load[i] += mu
    return float(np.median(load / (load + np.asarray(pool.own))))

def tail_measures(p, w=None):
    """VaR, TVaR and (with w[j, s] = E[L_j 1{L = s}]) the atom-split Euler allocation, from a pmf on 0..h."""
    F = np.cumsum(p); v = int(np.searchsorted(F, ALPHA - 1e-15)); s = np.arange(len(p))
    tv = (np.sum(s[v + 1:] * p[v + 1:]) + (F[v] - ALPHA) * v) / (1 - ALPHA)
    if w is None: return v, tv
    A = (w[:, v + 1:].sum(1) + (F[v] - ALPHA) / p[v] * w[:, v]) / (1 - ALPHA)
    return v, tv, A

def exact(pool):
    t0 = time.perf_counter()
    p, w, info = tw_alloc(pool)                       # loss pmf and all n allocation weights, one forward-backward pass
    cnt, _ = tw_solve(pool, "count", kcap=3)
    v, tv, A = tail_measures(p, w)
    return dict(v=v, tv=tv, A=A, p3=float(np.asarray(cnt).ravel()[3]), time=time.perf_counter() - t0, width=info["width"],
                mean=float(np.arange(len(p)) @ p))

def simulate(pool, N, rng):
    """N simulated terms -> per-region capped steps X (N x n, int8)."""
    n = pool.n; cnt = np.empty((N, n), np.int32)
    for i in range(n): cnt[:, i] = rng.poisson(pool.t * pool.own[i], N)
    for S, mu in pool.shocks:
        k = rng.poisson(pool.t * mu, N)
        for i in S: cnt[:, i] += k
    X = np.zeros((N, n), np.int8)
    for i in range(n):
        cdf = np.cumsum(pool.sev[i]); c = pool.caps[i]; tot = np.zeros(N, np.int32)
        for j in range(int(cnt[:, i].max())):
            m = cnt[:, i] > j; tot[m] += np.searchsorted(cdf, rng.random(int(m.sum())) * cdf[-1]) + 1
        X[:, i] = np.minimum(tot, c)
    return X

def mc_estimates(pool, N, rng):
    X = simulate(pool, N, rng); u = np.asarray(pool.unit); Li = X.astype(np.int32) * u; L = Li.sum(1)
    Ls = np.sort(L); v = int(Ls[int(math.ceil(ALPHA * N)) - 1])               # empirical VaR
    above, at = L > v, L == v; Fv = np.mean(L <= v); pv = np.mean(at)
    tv = (np.sum(L[above]) / N + (Fv - ALPHA) * v) / (1 - ALPHA)
    A = (Li[above].sum(0) / N + (Fv - ALPHA) / pv * Li[at].sum(0) / N) / (1 - ALPHA)
    caps = np.asarray(pool.caps); p3 = np.mean((X >= caps).sum(1) >= 3)
    return v, tv, A, p3

if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [10, 30, 100, 300]
    R = 20
    for n in sizes:
        pool = coast_pool(n, seed=n); ex = exact(pool)
        print(f"\n=== coast pool, n = {n} (caps 2-4, units 1-5 x USD 10m, {len(pool.shocks)} local shocks) ===")
        print(f"exact elimination: {ex['time']:.2f} s for the loss distribution, {n} allocation weights and P(>=3 exhausted); "
              f"width {ex['width']:.1f} bits")
        print(f"  mean loss {ex['mean']*10:.1f}m, VaR99.5 {ex['v']*10}m, TVaR99.5 {ex['tv']*10:.1f}m, P(>=3 exhausted) {ex['p3']:.3e}; "
              f"allocations sum {ex['A'].sum()*10:.1f}m, range {ex['A'].min()*10:.2f}-{ex['A'].max()*10:.2f}m")
        for N in (10**4, 10**5, 10**6):
            if N * n > 2 * 10**8: continue
            rng = np.random.default_rng(1000 + n); t0 = time.perf_counter(); est = [mc_estimates(pool, N, rng) for _ in range(R)]
            dt = (time.perf_counter() - t0) / R
            ev = np.array([e[0] for e in est]); et = np.array([e[1] for e in est]); eA = np.array([e[2] for e in est]); e3 = np.array([e[3] for e in est])
            rel = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)) / abs(b))
            rA = np.sqrt(np.mean((eA - ex["A"]) ** 2, 0)) / np.abs(ex["A"])
            need = lambda r: N * (r / 0.01) ** 2
            print(f"  MC N={N:>8d} ({dt:6.2f} s/run): rel. RMSE VaR {rel(ev, ex['v']):.3f}, TVaR {rel(et, ex['tv']):.4f}, "
                  f"allocation median {np.median(rA):.3f} / worst {rA.max():.3f}, P(>=3) {rel(e3, ex['p3']):.3f}"
                  f"  -> terms for 1%: TVaR {need(rel(et, ex['tv'])):.1e}, median allocation {need(np.median(rA)):.1e}, "
                  f"worst allocation {need(rA.max()):.1e}", flush=True)

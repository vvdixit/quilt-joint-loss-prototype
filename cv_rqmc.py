"""Stronger plain-simulation baselines (16 Nov 2026): control variates and randomised quasi-Monte Carlo for every region's
TVaR allocation, on four pools (coast 2-3 weak/strong 100, 6x6 grid strong, India weak).
 plain   : hetero_benchmark-style event simulation, atom-split empirical TVaR allocation
 CV      : the same draws, each region's allocation regressed on controls with exactly known means: the region's own loss
           l_i X_i (mean from its marginal, a single-region computation) and the pool loss L (sum of the marginal means);
           A_i^cv = A_i - b_i'(mean(C) - E[C]), b_i fitted on the draws (per-draw tail contribution on the controls)
 RQMC    : scrambled Sobol (scipy.stats.qmc) for the Poisson counts of every region's own events and every shock (inverse
           cdf), pseudo-random severities; 2^16 points per replication
R = 16 replications of N = 65,536 terms; relative RMSE against the exact allocations; reported: median over regions of the
variance ratio plain/method (above 1 = method better), and worst-region RMSE ratio.
Run: OMP_NUM_THREADS=1 python3 cv_rqmc.py > cv_rqmc.txt"""
import math, time, numpy as np
from scipy.stats import qmc, poisson
from scipy.linalg import expm
from complexity import tw_alloc
from hetero_benchmark import tail_measures, ALPHA
from allocation_benchmark2 import make
from chain_order import best_representation

def counts(pool, N, rng, sob=None):
    t = pool.t; n = pool.n; lam = [t * x for x in pool.own] + [t * mu for _, mu in pool.shocks]
    U = sob.random(N) if sob is not None else rng.random((N, len(lam)))
    K = np.column_stack([poisson.ppf(np.clip(U[:, j], 1e-15, 1 - 1e-15), lam[j]) for j in range(len(lam))]).astype(np.int32)
    cnt = K[:, :n].copy()
    for e, (S, mu) in enumerate(pool.shocks):
        for i in S: cnt[:, i] += K[:, n + e]
    return cnt

def losses(pool, cnt, rng):
    N, n = cnt.shape; X = np.zeros((N, n), np.int32)
    for i in range(n):
        cdf = np.cumsum(pool.sev[i]); c = pool.caps[i]; tot = np.zeros(N, np.int32)
        for j in range(int(cnt[:, i].max())):
            m = cnt[:, i] > j; tot[m] += np.searchsorted(cdf, rng.random(int(m.sum())) * cdf[-1]) + 1
        X[:, i] = np.minimum(tot, c)
    return X * np.asarray(pool.unit)

def alloc(Li, cv_means=None):
    N = len(Li); L = Li.sum(1); v = np.sort(L)[int(math.ceil(ALPHA * N)) - 1]
    w = (L > v).astype(float); at = L == v; w[at] = ((1 - ALPHA) * N - (L > v).sum()) / max(at.sum(), 1)
    Y = Li * w[:, None] / (1 - ALPHA); A = Y.mean(0)
    if cv_means is None: return A
    C = np.column_stack([Li, L]); mC = np.r_[cv_means, cv_means.sum()]
    out = np.empty_like(A)
    for i in range(Li.shape[1]):
        Z = np.column_stack([C[:, i], C[:, -1]]); Zc = Z - Z.mean(0); b = np.linalg.lstsq(Zc, Y[:, i] - Y[:, i].mean(), rcond=None)[0]
        out[i] = A[i] - b @ (Z.mean(0) - mC[[i, -1]])
    return out

def marginal_means(pool):
    m = np.zeros(pool.n); lam = np.array(pool.own, float)
    for S, mu in pool.shocks:
        for i in S: lam[i] += mu
    for i in range(pool.n):
        c = pool.caps[i]; M = pool.M(i); e0 = np.zeros(c + 1); e0[0] = 1; p = expm(pool.t * lam[i] * (M - np.eye(c + 1))) @ e0
        m[i] = pool.unit[i] * (np.arange(c + 1) @ p)
    return m

for geo, st, size, seed in (("coast", "weak", "100", 100), ("coast", "strong", "100", 100), ("grid", "strong", "6x6", 1), ("india", "weak", "36", 1)):
    pool = make(geo, st, size, seed); obj, kind, _ = best_representation(pool)
    p, w, _ = tw_alloc(obj, order="minfill", chunk="auto"); v, tv, Aex = tail_measures(p, w); mm = marginal_means(pool)
    R, N = 16, 2 ** 16; E = {"plain": [], "CV": [], "RQMC": [], "RQMC+CV": []}; T = {k: 0.0 for k in E}
    for r in range(R):
        rng = np.random.default_rng(100 + r); c = time.process_time(); Li = losses(pool, counts(pool, N, rng), rng); tp = time.process_time() - c
        E["plain"].append(alloc(Li)); T["plain"] += tp; c = time.process_time(); E["CV"].append(alloc(Li, mm)); T["CV"] += tp + time.process_time() - c
        sob = qmc.Sobol(d=pool.n + len(pool.shocks), scramble=True, seed=200 + r); c = time.process_time(); Lq = losses(pool, counts(pool, N, rng, sob), rng); tq = time.process_time() - c
        E["RQMC"].append(alloc(Lq)); T["RQMC"] += tq; c = time.process_time(); E["RQMC+CV"].append(alloc(Lq, mm)); T["RQMC+CV"] += tq + time.process_time() - c
    mse = {k: ((np.array(v) - Aex) ** 2).mean(0) for k, v in E.items()}
    line = []
    for k in ("CV", "RQMC", "RQMC+CV"):
        ratio = mse["plain"] / mse[k]; eff = ratio * T["plain"] / T[k]
        line.append(f"{k}: variance ratio median {np.median(ratio):.2f} [{np.quantile(ratio, .1):.2f}, {np.quantile(ratio, .9):.2f}], worst-region RMSE ratio "
                    f"{np.sqrt(mse['plain'].max() / mse[k].max()):.2f}, time-adjusted efficiency median {np.median(eff):.2f}")
    print(f"{geo} {st} {size} (n={pool.n}): " + " | ".join(line), flush=True)

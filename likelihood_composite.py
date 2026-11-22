"""
Composite-likelihood baseline for Paper I Section 4.4 (review 5, 14 Nov 2026).

The referee's point: the method of moments in likelihood_fit.py (two co-trigger frequencies) is a weak baseline.  The
standard estimator when the full likelihood is thought intractable is the pairwise composite likelihood (Varin, Reid &
Firth 2011): sum over years and over all pairs of countries of log P(X_i = x_ti, X_j = x_tj), maximised.  Here the
bivariate laws are computed exactly from the same annual model (the MPS of likelihood_fit.annual_mps, cutoff 1e-14), so
the comparison isolates what the full joint record adds over its pairwise margins.  Also run: adjacent pairs only.
Same synthetic records as likelihood_fit.py (n = 10, true window rate 0.010, pool-wide 0.005, seeds 100 + r, 30
replications, 40 / 200 / 1000 years), same start and optimiser.
Usage: python3 likelihood_composite.py > likelihood_composite.txt
"""
import time, itertools
import numpy as np
from scipy.optimize import minimize
from likelihood_fit import annual_mps, simulate, D

def pair_tables(psi, pairs):
    """P(X_i = a, X_j = b) for every pair (i, j), from left and right environments of the MPS."""
    n = len(psi.A); L = [np.ones(1)]
    for A in psi.A: L.append(np.einsum("l,lxr->r", L[-1], A))
    R = [np.ones(1)]
    for A in reversed(psi.A): R.append(np.einsum("lxr,r->l", A, R[-1]))
    R = R[::-1]                                                  # R[s] = right environment from site s on
    out = {}
    for i, j in pairs:
        v = np.einsum("l,lxr->xr", L[i], psi.A[i])               # [a, bond]
        for s in range(i + 1, j): v = np.einsum("xl,lr->xr", v, psi.A[s].sum(1))
        out[(i, j)] = np.einsum("xl,lyr,r->xy", v, psi.A[j], R[j + 1])
    return out

def cloglik(theta_log, X, n, pairs):
    psi = annual_mps(n, *np.exp(theta_log))
    if psi is None: return -1e12
    tab = pair_tables(psi, pairs)
    return sum(np.log(np.maximum(tab[(i, j)][X[:, i], X[:, j]], 1e-300)).sum() for i, j in pairs)

def cle(X, n, x0, pairs):
    res = minimize(lambda x: -cloglik(x, X, n, pairs), x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=400))
    return np.exp(res.x)

if __name__ == "__main__":
    TRUE = np.array([0.010, 0.005]); n = 10; x0 = np.log([0.005, 0.0025]); R = 30
    allp = list(itertools.combinations(range(n), 2)); adj = [(i, i + 1) for i in range(n - 1)]
    psi = annual_mps(5, *TRUE); full = psi.A[0]
    for A in psi.A[1:]: full = np.tensordot(full, A, axes=([-1], [0]))
    full = full[0, ..., 0]; tab = pair_tables(psi, [(0, 3), (1, 2)])
    print(f"check n=5: pair tables vs full joint, max |diff| {max(np.abs(tab[(0, 3)] - full.sum((1, 2, 4))).max(), np.abs(tab[(1, 2)] - full.sum((0, 3, 4))).max()):.1e}")
    for Y in (40, 200, 1000):
        est = {"pairwise, all pairs": [], "pairwise, adjacent": []}; t0 = time.time()
        for r in range(R):
            X = simulate(n, *TRUE, Y, np.random.default_rng(100 + r))
            est["pairwise, all pairs"].append(cle(X, n, x0, allp)); est["pairwise, adjacent"].append(cle(X, n, x0, adj))
        for name, E in est.items():
            E = np.array(E); rm = np.sqrt(((E - TRUE) ** 2).mean(0)) / TRUE; bias = (np.median(E, 0) - TRUE) / TRUE
            print(f"n={n}, Y={Y} years, {R} replications: {name:20s} rel. RMSE window {rm[0]:6.1%}, pool {rm[1]:6.1%}; "
                  f"median bias {bias[0]:+6.1%}, {bias[1]:+6.1%}", flush=True)
        print(f"   ({time.time() - t0:.0f} s)", flush=True)

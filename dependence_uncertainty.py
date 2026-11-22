"""
Capital allocation when dependence is not identified (review 5, 14 Nov 2026): the six-country Central Asian earthquake pool
of usgs_pool.py (same proxy trigger t1 = 4.60, USGS M >= 5 1973-2025, marginals fitted first, bordering-pair shock share
kappa the only dependence parameter).

 1. exact likelihood of the 53 annual joint records on a grid of kappa (usgs_pool.loglik); posterior under a flat prior
    on [0, 0.6] (normalised likelihood on the grid).
 2. at every grid point, the exact 3-year loss pmf p_kappa and allocation weights w_i,kappa (usgs_pool.loss_pass).
 3. predictive allocation: the loss law of the pool when kappa is uncertain is the posterior mixture of p_kappa, and the
    weights mix the same way, so the predictive TVaR and allocations follow exactly from the mixed (p, w) -- no nested
    simulation and no Monte Carlo noise on top of parameter uncertainty.
 4. compared with: the plug-in allocation at the maximum-likelihood kappa, at independence, and the posterior spread
    (5-95%) of the plug-in allocation across kappa; and the derivative dA_i/dkappa at the MLE (central differences of
    exact passes), which gives the first-order allocation risk sd(kappa) * dA_i/dkappa.
Run:  python3 -I dependence_uncertainty.py data/usgs/usgs_centralasia_M5_1973_2025.csv > dependence_uncertainty.txt
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from usgs_fit import load, smax, steps, annual, fit_marginals, COUNTRIES
from usgs_pool import build, loglik, loss_pass, var_tvar, STEP

def term(Lam, w, k):
    b = build(Lam, w, np.array([k, 0.0, 0.0]), 3.0); p, _ = loss_pass(b)
    W = np.array([loss_pass(b, i)[1] for i in range(len(COUNTRIES))]); return p, W

if __name__ == "__main__":
    ev = load(sys.argv[1]); S = smax(ev); X = annual(ev, steps(S, 4.60)); Lam, w, _ = fit_marginals(X)
    grid = np.linspace(0.0, 0.6, 61)
    grid = np.array([k for k in grid if build(Lam, w, np.array([k, 0.0, 0.0]), 3.0) is not None])   # feasible: own rates >= 0
    ll = np.array([loglik(np.array([k, 0.0, 0.0]), Lam, w, X) for k in grid])
    post = np.exp(ll - ll.max()); post /= post.sum(); khat = grid[np.argmax(ll)]
    mean_k = float((grid * post).sum()); sd_k = float(np.sqrt(((grid - mean_k) ** 2 * post).sum()))
    cdf = np.cumsum(post); q = lambda a: float(grid[np.searchsorted(cdf, a)])
    print(f"proxy trigger 4.60; 53 annual records; kappa (bordering-pair share) grid 0..{grid[-1]:.2f} step 0.01 (largest share keeping every own rate >= 0), flat prior")
    print(f"MLE kappa {khat:.2f}; posterior mean {mean_k:.3f}, sd {sd_k:.3f}, 90% interval [{q(0.05):.2f}, {q(0.95):.2f}]; P(kappa < 0.05) {post[grid < 0.05].sum():.3f}")
    P, Ws, T, As = [], [], [], []
    for k in grid:
        p, W = term(Lam, w, k); v, tv, A = var_tvar(p, 0.995, W); P.append(p); Ws.append(W); T.append(tv); As.append(A)
    L = max(len(p) for p in P); P = np.array([np.pad(p, (0, L - len(p))) for p in P]); Ws = np.array([np.pad(W, ((0, 0), (0, L - W.shape[1]))) for W in Ws])
    T, As = np.array(T), np.array(As)
    pm = (post[:, None] * P).sum(0); Wm = (post[:, None, None] * Ws).sum(0); vm, tvm, Am = var_tvar(pm, 0.995, Wm)
    i0 = 0; ih = int(np.argmax(ll)); spread = [(As[:, i][np.argsort(As[:, i])], ) for i in range(len(COUNTRIES))]
    lo = [float(As[:, i][np.searchsorted(cdf, 0.05)]) for i in range(len(COUNTRIES))]
    order = lambda a: (np.searchsorted(cdf, a))
    def wq(x, a):                                                      # posterior quantile of a function of kappa
        o = np.argsort(x); c = np.cumsum(post[o]); return float(x[o][np.searchsorted(c, a)])
    print(f"\n3-year 99.5% TVaR (USD m): independence {T[i0]:.1f}; plug-in at MLE {T[ih]:.1f}; predictive (posterior mixture) {tvm:.1f}; "
          f"posterior 5-95% of the plug-in TVaR [{wq(T, .05):.1f}, {wq(T, .95):.1f}]")
    print(f"{'country':>12s} | {'indep.':>7s} {'plug-in':>8s} {'predictive':>10s} {'pred./plug-in':>13s} | {'plug-in over posterior 5-95%':>30s} | {'dA/dkappa':>9s} {'sd(kappa)*dA/dk':>16s}")
    h = 0.01
    for i, c in enumerate(COUNTRIES):
        d = (As[ih + 1, i] - As[ih - 1, i]) / (2 * h) if 0 < ih < len(grid) - 1 else np.nan
        print(f"{c:>12s} | {As[i0, i]:7.1f} {As[ih, i]:8.1f} {Am[i]:10.1f} {Am[i] / As[ih, i] - 1:+12.1%} | [{wq(As[:, i], .05):6.1f}, {wq(As[:, i], .95):6.1f}] "
              f"({(wq(As[:, i], .95) - wq(As[:, i], .05)) / As[ih, i]:5.0%} of plug-in) | {d:9.1f} {sd_k * d:16.1f}")
    print(f"{'sum':>12s} | {As[i0].sum():7.1f} {As[ih].sum():8.1f} {Am.sum():10.1f}")

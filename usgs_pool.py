"""
Paper 1, Section 5.10 (real data): the six-country Central Asian earthquake pool, losses in USD.

Run:  python3 -I usgs_pool.py data/usgs/usgs_centralasia_M5_1973_2025.csv 4.60   (-> usgs_pool.txt, trigger t1 = 4.60)
      python3 -I usgs_pool.py data/usgs/usgs_centralasia_M5_1973_2025.csv        (-> usgs_pool_t039.txt, calibrated to 3.9%)

Same proxy trigger and annual records as usgs_fit.py.  Dependence is now parametrised by SHARES: a bordering pair
(a, b) has shock rate kappa_b * min(Lambda_a, Lambda_b), a mutually-bordering triple kappa_t * min over its members,
the pool-wide shock kappa_p * min over all.  A common absolute rate was capped by Kazakhstan's low marginal rate;
shares are not.  Losses follow the ADB earthquake cover: USD 17.5m per quarter step, capped at USD 70m per country
(annually for the historical as-if record; cumulatively over the three-year term for the model).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from tn_full import GMPS
import cross_peril
from cross_peril import apply_shock
from usgs_fit import (load, smax, steps, annual, fit_marginals, entries, Mmix, COUNTRIES, BORDERS, TRIPLES, IDX, YEARS, D, C)
STEP = 17.5                                                    # USD m per quarter step
NAMES = ["pairs", "triples", "pool"]

def shock_list(Lam, kappa):
    out = []
    if kappa[0] > 0: out += [([IDX[a], IDX[b]], kappa[0] * min(Lam[IDX[a]], Lam[IDX[b]])) for a, b in BORDERS]
    if kappa[1] > 0: out += [([IDX[c] for c in t], kappa[1] * min(Lam[IDX[c]] for c in t)) for t in TRIPLES]
    if kappa[2] > 0: out.append((list(range(len(COUNTRIES))), kappa[2] * min(Lam)))
    return out

def build(Lam, w, kappa, T=1.0):
    n = len(COUNTRIES); sh = shock_list(Lam, kappa); own = np.array(Lam, float).copy()
    for S, r in sh:
        for i in S: own[i] -= r
    if (own < -1e-12).any(): return None                  # a zero-rate member just carries no own events
    M = Mmix(w); psi = GMPS([D] * n); cross_peril.T = T
    for i in range(n): psi.apply_local(i, expm(T * max(own[i], 0.0) * (M - np.eye(D))))
    for S, r in sh:
        if r > 0: apply_shock(psi, sorted(S), r, 1.0, [M] * n, 1e-15)
    return psi

def loglik(kappa, Lam, w, X):
    psi = build(Lam, w, kappa)
    return -1e12 if psi is None else np.log(np.maximum(entries(psi, X), 1e-300)).sum()

def fit(Lam, w, X, free):
    def unpack(x): k = np.zeros(3); k[list(free)] = np.exp(x); return k
    best = None
    for s in (0.02, 0.05, 0.1, 0.2):
        r = minimize(lambda x: -loglik(unpack(x), Lam, w, X), np.log(np.full(len(free), s)), method="Nelder-Mead",
                     options=dict(maxiter=1500, xatol=1e-5, fatol=1e-9))
        if best is None or r.fun < best.fun: best = r
    return unpack(best.x), -best.fun

def profile(kappa, j, Lam, w, X, llhat):
    others = [i for i in range(3) if i != j and kappa[i] > 0]
    def prof(v):
        k = kappa.copy(); k[j] = v
        if not others: return loglik(k, Lam, w, X)
        def nll(x): kk = k.copy(); kk[others] = np.exp(x); return -loglik(kk, Lam, w, X)
        return -minimize(nll, np.log(kappa[others]), method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-4)).fun
    grid = np.concatenate([[0.0], np.geomspace(kappa[j] / 20, min(kappa[j] * 20, 1.0), 31)])
    ll = np.array([prof(v) for v in grid]); ok = grid[ll >= llhat - 1.92]
    return ok.min(), ok.max()

def loss_pass(psi, mark=None):
    """distribution of S = total quarter steps, and w(s) = E[steps_mark 1{S = s}]."""
    v = np.ones((1, 1)); u = np.zeros((1, 1))
    for k, A in enumerate(psi.A):
        Sx = v.shape[1]; nv = np.zeros((A.shape[2], Sx + C)); nu = np.zeros_like(nv)
        for x in range(D):
            M = A[:, x, :]; nv[:, x:x + Sx] += M.T @ v; nu[:, x:x + Sx] += M.T @ u
            if k == mark: nu[:, x:x + Sx] += x * (M.T @ v)
        v, u = nv, nu
    return v[0], u[0]

def var_tvar(p, alpha, W=None):
    F = np.cumsum(p); v = int(np.searchsorted(F, alpha - 1e-12)); s = np.arange(len(p))
    frac = (F[v] - alpha) / p[v] if p[v] > 0 else 0.0
    tv = ((s[v + 1:] * p[v + 1:]).sum() + frac * v * p[v]) / (1 - alpha)
    A = None if W is None else np.array([(wi[v + 1:].sum() + frac * wi[v]) / (1 - alpha) for wi in W])
    return v * STEP, tv * STEP, (None if A is None else A * STEP)

def exhausted(psi):
    v = np.zeros((1, 1)); v[0, 0] = 1
    for A in psi.A:
        Sx = v.shape[1]; new = np.zeros((A.shape[2], Sx + 1))
        new[:, :Sx] += A[:, :C, :].sum(1).T @ v; new[:, 1:] += A[:, C, :].T @ v; v = new
    return v[0]

def countries_paying(psi):
    v = np.zeros((1, 1)); v[0, 0] = 1
    for A in psi.A:
        Sx = v.shape[1]; new = np.zeros((A.shape[2], Sx + 1))
        new[:, :Sx] += A[:, 0, :].T @ v; new[:, 1:] += A[:, 1:, :].sum(1).T @ v; v = new
    return v[0]

if __name__ == "__main__":
    ev = load(sys.argv[1]); S = smax(ev)
    if len(sys.argv) > 2:                      # fixed trigger, e.g. 4.60 (the proposal's sensitivity case, usgs_pool.txt)
        t1 = float(sys.argv[2])
    else:                                      # calibrate to the bond's 3.9% attachment (usgs_pool_t039.txt)
        t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(S, t))[:, [3, 4]].astype(bool).mean() - 0.039))
    K = steps(S, t1); X = annual(ev, K); Y = len(YEARS)
    L = X * STEP
    print("per-country annual attachment frequency at this threshold: " + ", ".join(f"{c[:3]} {f:.3f}" for c, f in zip(COUNTRIES, (X > 0).mean(0))), flush=True)
    print(f"proxy trigger t1 = {t1:.2f}; {Y} years ({YEARS[0]}-{YEARS[-1]}); payout USD {STEP}m per quarter step, cap USD 70m per country-year", flush=True)
    print("\nAs-if historical annual pool payouts (USD m), years with any payout:", flush=True)
    for t in np.nonzero(L.sum(1))[0]:
        print(f"  {YEARS[t]}: total {L[t].sum():6.1f}   " + ", ".join(f"{COUNTRIES[i][:3]} {L[t, i]:.1f}" for i in np.nonzero(L[t])[0]), flush=True)
    tot = L.sum(1)
    print(f"  mean annual pool payout USD {tot.mean():.2f}m; years paying {int((tot > 0).sum())}/{Y}; largest year USD {tot.max():.1f}m "
          f"({YEARS[int(tot.argmax())]}); per country mean: " + ", ".join(f"{c[:3]} {m:.2f}" for c, m in zip(COUNTRIES, L.mean(0))), flush=True)

    Lam, w, _ = fit_marginals(X)
    print(f"\nmarginals: step mix {np.round(w, 3)}; total rates " + ", ".join(f"{c[:3]} {l:.4f}" for c, l in zip(COUNTRIES, Lam)), flush=True)
    models = [("independent", []), ("bordering pairs", [0]), ("pairs + triples", [0, 1]), ("pairs + triples + pool", [0, 1, 2])]
    fits = []
    for name, free in models:
        if free: k, ll = fit(Lam, w, X, free)
        else: k, ll = np.zeros(3), loglik(np.zeros(3), Lam, w, X)
        fits.append((name, k, ll, len(free)))
    print("\nexact likelihood of the 53 annual joint records (shares of the smaller country's event rate):", flush=True)
    for name, k, ll, d in fits:
        print(f"  {name:24s} log-lik {ll:9.3f}  AIC {2*d - 2*ll:7.2f}  kappa_pairs {k[0]:.3f}  kappa_triples {k[1]:.3f}  kappa_pool {k[2]:.3f}", flush=True)
    lr = 2 * (fits[1][2] - fits[0][2]); lr2 = 2 * (fits[2][2] - fits[1][2])
    print(f"  likelihood ratio, pairs vs independent: {lr:.2f}; triples vs pairs: {lr2:.2f} (chi2_1 5% point 3.84; boundary: halve p)", flush=True)
    best = min(fits, key=lambda f: 2 * f[3] - 2 * f[2]); print(f"  lowest AIC: {best[0]}", flush=True)
    for j in range(3):
        if best[1][j] > 0:
            lo, hi = profile(best[1].copy(), j, Lam, w, X, best[2]); print(f"  profile 95% interval kappa_{NAMES[j]}: [{lo:.3f}, {hi:.3f}]", flush=True)
    kb = best[1]; sh = shock_list(Lam, kb)
    pred = {2: sum(r for Sx, r in sh if len(Sx) == 2) * Y, 3: sum(r for Sx, r in sh if len(Sx) >= 3) * Y}
    trig = K > 0; obs2 = int((trig.sum(1) == 2).sum()); obs3 = int((trig.sum(1) >= 3).sum())
    print(f"\nevent-level check (catalogue not used by the fit): shared events in {Y} years predicted {pred[2]:.1f} (pairs) + "
          f"{pred[3]:.1f} (3+ countries); observed {obs2} + {obs3}", flush=True)

    print("\nPool losses (USD m) under each fitted model:", flush=True)
    print(f"{'model':>24s} | {'annual: E[L]':>12s} {'P(L>0)':>7s} {'P(>=2 pay)':>10s} {'VaR99':>6s} {'TVaR99':>7s} | "
          f"{'3-yr: E[L]':>10s} {'P(L>=140)':>9s} {'VaR99.5':>7s} {'TVaR99.5':>8s} {'P(1+ exh)':>9s} {'P(2+ exh)':>9s}", flush=True)
    term = {}
    for name, k, ll, d in fits:
        a = build(Lam, w, k, 1.0); p1, _ = loss_pass(a); cp = countries_paying(a)
        v99, tv99, _ = var_tvar(p1, 0.99)
        b = build(Lam, w, k, 3.0); p3, _ = loss_pass(b); ex = exhausted(b); term[name] = (b, p3)
        v995, tv995, _ = var_tvar(p3, 0.995); s = np.arange(len(p3))
        print(f"{name:>24s} | {(np.arange(len(p1)) * p1).sum() * STEP:12.2f} {1 - p1[0]:7.3f} {cp[2:].sum():10.4f} {v99:6.1f} {tv99:7.1f} | "
              f"{(s * p3).sum() * STEP:10.2f} {p3[8:].sum():9.4f} {v995:7.1f} {tv995:8.1f} {ex[1:].sum():9.4f} {ex[2:].sum():9.5f}", flush=True)
    print(f"{'as-if history':>24s} | {tot.mean():12.2f} {(tot > 0).mean():7.3f} {((L > 0).sum(1) >= 2).mean():10.4f}", flush=True)

    print("\nPer-country share of the pool's 3-year 99.5% TVaR (USD m) and standalone 3-year 99.5% TVaR:", flush=True)
    for name in ("independent", best[0]):
        b, p3 = term[name]; W = [loss_pass(b, i)[1] for i in range(len(COUNTRIES))]
        v, tv, A = var_tvar(p3, 0.995, W)
        stand = []
        for i in range(len(COUNTRIES)):
            env = np.ones((1,))
            for kk, Ak in enumerate(b.A):
                if kk == i: break
                env = env @ Ak.sum(1)
            right = np.ones((1,))
            for Ak in reversed(b.A[i + 1:]): right = Ak.sum(1) @ right
            pi = np.einsum("l,lxr,r->x", env, b.A[i], right); stand.append(var_tvar(pi, 0.995)[1])
        print(f"  {name:24s} pool TVaR {tv:6.1f}; allocation " + ", ".join(f"{c[:3]} {x:5.1f}" for c, x in zip(COUNTRIES, A)) +
              f" (sum {A.sum():.1f}); standalone " + ", ".join(f"{c[:3]} {x:5.1f}" for c, x in zip(COUNTRIES, stand)) + f" (sum {sum(stand):.1f})", flush=True)

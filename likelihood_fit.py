"""
Paper 1: calibrating shock rates by exact likelihood from joint multi-country records.

Data: Y years of each country's capped annual earthquake payout level (0..4 quarter steps), jointly across n
countries -- what a parametric programme's payout history records -- with no attribution of payouts to events.
Model: own events plus regional fatal shocks on every window of three neighbouring countries (rate mu_w) and a
pool-wide shock hitting every country (rate mu_p); each country keeps its ADB base marginal (own rate = base rate
minus its shock exposure), so the data identify only the dependence.  The likelihood of one year is one entry of
the annual joint distribution, P(X = x_t): a single MPS contraction, O(n chi^2).  Exact log-likelihood
l(theta) = sum_t log P_theta(X = x_t), maximised over (log mu_w, log mu_p).
Compared with an exact method of moments (adjacent and distant co-trigger frequencies matched with the exact
model), over replicated synthetic records.
"""
import numpy as np, math, time, sys, itertools
from scipy.linalg import expm
from scipy.optimize import minimize, brentq
from tn_mps import MPS, M_of, D, L_K, L_T, lam_K, lam_T, C_PAIR
C = D - 1

def setup(n, mu_w, mu_p):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]
    cover = np.array([sum(1 for a in range(n - 2) if a <= i < a + 3) for i in range(n)])
    own = Ls - mu_w * cover - mu_p
    return own, ws, [M_of(w) for w in ws]

def window_mpo(psi, sites, rate, Ms, T=1.0):
    lt = T * rate; pi = [math.exp(-lt) * lt ** k / math.factorial(k) for k in range(C)]; pi.append(1 - sum(pi)); K = len(pi)
    a, b = sites[0], sites[-1]
    for s in range(a, b + 1):
        Wk = np.array([np.linalg.matrix_power(Ms[s], k) if s in sites else np.eye(D) for k in range(K)])
        A = psi.A[s]; l, _, r = A.shape
        if s == a:   B = np.einsum("koi,lir->lokr", Wk * np.array(pi)[:, None, None], A).reshape(l, D, K * r)
        elif s == b: B = np.einsum("koi,lir->klor", Wk, A).reshape(K * l, D, r)
        else:        B = np.einsum("koi,lir,kq->klo" "qr", Wk, A, np.eye(K)).reshape(K * l, D, K * r)
        psi.A[s] = B

def annual_mps(n, mu_w, mu_p, tol=1e-14):
    own, ws, Ms = setup(n, mu_w, mu_p)
    if (own <= 0).any(): return None
    psi = MPS(n)
    for i in range(n): psi.apply_local(i, expm(own[i] * (Ms[i] - np.eye(D))))
    for a in range(n - 2):
        if mu_w > 0: window_mpo(psi, list(range(a, a + 3)), mu_w, Ms); psi.compress(tol)
    if mu_p > 0: window_mpo(psi, list(range(n)), mu_p, Ms); psi.compress(tol)
    return psi

def entries(psi, X):
    """P(X = x_t) for every row of X (years x countries), one contraction per year, vectorised over years."""
    v = np.ones((len(X), 1))
    for s, A in enumerate(psi.A): v = np.einsum("tl,tlr->tr", v, A[:, X[:, s], :].transpose(1, 0, 2))
    return v[:, 0]

def loglik(theta_log, X, n):
    mu_w, mu_p = np.exp(theta_log); psi = annual_mps(n, mu_w, mu_p)
    if psi is None: return -1e12
    p = entries(psi, X)
    return np.log(np.maximum(p, 1e-300)).sum()

def simulate(n, mu_w, mu_p, Y, rng):
    own, ws, Ms = setup(n, mu_w, mu_p); X = np.zeros((Y, n), int)
    def hit(t, i, cnt):
        for _ in range(cnt): X[t, i] = min(X[t, i] + 1 + rng.choice(4, p=ws[i]), C)
    for t in range(Y):
        for i in range(n): hit(t, i, rng.poisson(own[i]))
        for a in range(n - 2):
            for _ in range(rng.poisson(mu_w)):
                for i in range(a, a + 3): hit(t, i, 1)
        for _ in range(rng.poisson(mu_p)):
            for i in range(n): hit(t, i, 1)
    return X

def cotrigger(X):
    T = X > 0; n = X.shape[1]
    adj = np.mean([np.mean(T[:, i] & T[:, i + 1]) for i in range(n - 1)])
    far = np.mean([np.mean(T[:, i] & T[:, j]) for i in range(n) for j in range(i + 3, n)])
    return adj, far

def model_cotrigger(n, mu_w, mu_p):
    psi = annual_mps(n, mu_w, mu_p)
    if psi is None: return np.nan, np.nan
    def pair(i, j):
        v = np.ones(1)
        for s, A in enumerate(psi.A):
            vec = np.ones(D) if s not in (i, j) else (np.arange(D) > 0).astype(float)
            v = np.einsum("l,lxr,x->r", v, A, vec)
        return v[0]
    return (np.mean([pair(i, i + 1) for i in range(n - 1)]),
            np.mean([pair(i, j) for i in range(n) for j in range(i + 3, n)]))

def mle(X, n, x0):
    res = minimize(lambda x: -loglik(x, X, n), x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=400))
    return np.exp(res.x), res.nfev

def mom(X, n, x0):
    adj, far = cotrigger(X)
    adj, far = max(adj, 1e-12), max(far, 1e-12)
    def obj(x):
        m = np.array(model_cotrigger(n, *np.exp(x)))
        if np.isnan(m).any(): return 1e6                   # infeasible: some own-event rate would be negative
        return (((m - np.array([adj, far])) / np.array([adj, far])) ** 2).sum()
    res = minimize(obj, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-14, maxiter=300))
    return np.exp(res.x)

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    TRUE = np.array([0.010, 0.005])                       # window and pool-wide shock rates per year
    if part in ("validate", "all"):
        n = 5; psi = annual_mps(n, *TRUE); full = psi.A[0]
        for A in psi.A[1:]: full = np.tensordot(full, A, axes=([-1], [0]))
        full = full[0, ..., 0]
        rng = np.random.default_rng(1); Xs = simulate(n, *TRUE, 200_000, rng)
        emp = np.zeros((D,) * n); np.add.at(emp, tuple(Xs.T), 1); emp /= len(Xs)
        mask = full > 1e-4
        print(f"validation n={n}: mass {full.sum():.12f}; MPS entries vs 2e5 simulated years on states with p > 1e-4: "
              f"max |z| {np.max(np.abs(emp[mask] - full[mask]) / np.sqrt(full[mask] * (1 - full[mask]) / len(Xs))):.2f}", flush=True)
        X = Xs[:7]; print(f"  entry contraction vs full tensor: max |diff| {np.abs(entries(psi, X) - full[tuple(X.T)]).max():.1e}", flush=True)
    if part in ("fit", "all"):
        n = 10; x0 = np.log([0.005, 0.0025]); R = 30
        for Y in (40, 200, 1000):
            est_mle, est_mom = [], []; t0 = time.time(); nfev = 0
            for r in range(R):
                X = simulate(n, *TRUE, Y, np.random.default_rng(100 + r))
                th, nf = mle(X, n, x0); est_mle.append(th); nfev += nf; est_mom.append(mom(X, n, x0))
            est_mle, est_mom = np.array(est_mle), np.array(est_mom); dt = time.time() - t0
            for name, E in (("exact MLE", est_mle), ("exact moments", est_mom)):
                rm = np.sqrt(((E - TRUE) ** 2).mean(0)) / TRUE; bias = (np.median(E, 0) - TRUE) / TRUE
                print(f"n={n}, Y={Y} years, {R} replications: {name:13s} rel. RMSE window {rm[0]:6.1%}, pool {rm[1]:6.1%}; "
                      f"median bias {bias[0]:+6.1%}, {bias[1]:+6.1%}", flush=True)
            print(f"   ({dt:.0f} s total; {nfev / R:.0f} likelihood evaluations per MLE fit)", flush=True)
    if part in ("scale", "all"):
        for n in (10, 30, 100):
            X = simulate(n, *TRUE, 40, np.random.default_rng(5)); t0 = time.time(); l = loglik(np.log(TRUE), X, n); dt = time.time() - t0
            t1 = time.time(); th, nf = mle(X, n, np.log([0.005, 0.0025])); dt2 = time.time() - t1
            print(f"n={n:4d}, 40 years: one exact log-likelihood {dt*1e3:.0f} ms; full MLE fit {nf} evaluations, {dt2:.1f} s, "
                  f"estimate window {th[0]:.4f}, pool {th[1]:.4f} (true {TRUE[0]}, {TRUE[1]})", flush=True)

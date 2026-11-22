"""
Paper 1: exact per-country capital allocation under caps.

Two-peril model of cross_peril.py (country loss L_i = 17.5m x eq quarter steps + 10m x rain trigger, capped at
USD 80m), any dependence configuration.  From the joint MPS, one transfer-matrix pass per country gives
w_i(s) = E[L_i 1{L = s}] on the whole portfolio-loss lattice, hence the TVaR (Euler / CTE) allocation

    A_i = ( sum_{s > v} w_i(s) + (F(v) - alpha) / p(v) * w_i(v) ) / (1 - alpha),   v = VaR_alpha(L),

which sums exactly to TVaR_alpha(L) with the atom at v split correctly.  Cost: n passes of O(n chi^2 S).
Validated against brute force on the dense joint distribution.  Allocation papers (Cossette et al. 2012, 2026;
Kim et al. 2019; Gao & Ren 2025) treat uncapped totals only.
"""
import numpy as np, time, sys, itertools
from cross_peril import build, merge_countries, dense, CONFIGS, STATE, EQ_U, RAIN_U
UNIT = 2.5e6
LOSS = np.array([EQ_U * a + RAIN_U * r for a, r in STATE])          # country loss in units, per merged state

def marked_pass(sites, mark):
    """returns p(s) and w(s) = E[L_mark 1{L = s}] (mark=None: only p)."""
    v = np.ones((1, 1)); u = np.zeros((1, 1)); Lmax = LOSS.max()
    for k, A in enumerate(sites):
        S = v.shape[1]; nv = np.zeros((A.shape[2], S + Lmax)); nu = np.zeros_like(nv)
        for x, l in enumerate(LOSS):
            M = A[:, x, :]
            nv[:, l:l + S] += M.T @ v
            nu[:, l:l + S] += M.T @ u
            if k == mark: nu[:, l:l + S] += l * (M.T @ v)
        v, u = nv, nu
    return v[0], u[0]

def tvar_alloc(p, W, alpha):
    F = np.cumsum(p); v = int(np.searchsorted(F, alpha - 1e-15)); s = np.arange(len(p))
    frac = (F[v] - alpha) / p[v] if p[v] > 0 else 0.0
    tvar = ((s[v + 1:] * p[v + 1:]).sum() + frac * v * p[v]) / (1 - alpha)
    A = np.array([(w[v + 1:].sum() + frac * w[v]) / (1 - alpha) for w in W])
    return v, tvar, A

def standalone(p_i, alpha):
    return tvar_alloc(p_i, [np.arange(len(p_i)) * p_i], alpha)[1]

def allocations(n, fam, alphas=(0.99, 0.995), tol=1e-13):
    t0 = time.time(); psi, _ = build(n, fam, tol=tol); sites = merge_countries(psi)
    p, _ = marked_pass(sites, None); W = [marked_pass(sites, i)[1] for i in range(n)]
    # standalone: marginal of country i, from the same MPS (contract all other sites)
    marg = []
    for i in range(n):
        env = np.ones((1,))
        for k, A in enumerate(sites):
            if k == i: break
            env = env @ A.sum(1)
        right = np.ones((1,))
        for A in reversed(sites[i + 1:]): right = A.sum(1) @ right
        pi = np.einsum("l,lxr,r->x", env, sites[i], right); pl = np.zeros(LOSS.max() + 1)
        np.add.at(pl, LOSS, pi); marg.append(pl)
    out = {}
    for a in alphas:
        v, tv, A = tvar_alloc(p, W, a); sa = np.array([standalone(m, a) for m in marg])
        out[a] = dict(VaR=v * UNIT, TVaR=tv * UNIT, A=A * UNIT, standalone=sa * UNIT)
    return out, psi.max_bond, time.time() - t0

def brute(n, fam, alpha):
    P = dense(n, fam)                                                 # dims [5,2]*n
    p = np.zeros(n * LOSS.max() + 1); W = np.zeros((n, len(p)))
    for idx in itertools.product(*[range(d) for d in P.shape]):
        pr = P[idx]
        if pr == 0: continue
        li = [EQ_U * idx[2 * i] + RAIN_U * idx[2 * i + 1] for i in range(n)]; s = sum(li)
        p[s] += pr; W[:, s] += pr * np.array(li)
    return tvar_alloc(p, W, alpha)

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("validate", "all"):
        print("validation: MPS allocation vs brute force on the dense joint distribution (n = 3, 4)", flush=True)
        for n in (3, 4):
            for name, fam in CONFIGS[1:]:
                out, chi, _ = allocations(n, fam, alphas=(0.99,), tol=1e-15); v, tv, A = brute(n, fam, 0.99)
                print(f"  n={n} {name:26s} TVaR {out[0.99]['TVaR']/1e6:9.4f} vs {tv*UNIT/1e6:9.4f}m; "
                      f"max |alloc diff| {np.abs(out[0.99]['A'] - A * UNIT).max():.1e} USD; sum alloc - TVaR "
                      f"{out[0.99]['A'].sum() - out[0.99]['TVaR']:.1e}", flush=True)
    if part in ("demo", "all"):
        for n, cfgs in ((10, CONFIGS), (30, [CONFIGS[0], ("regional + climate year", ["region", "pool"])])):
            print(f"\nn = {n} countries: 99.5% TVaR allocation (USD m); marginals identical in every configuration", flush=True)
            for name, fam in cfgs:
                out, chi, dt = allocations(n, fam)
                o = out[0.995]; A = o["A"] / 1e6; sa = o["standalone"] / 1e6
                print(f"  {name:26s} bond {chi:4d} {dt:7.1f}s  VaR {o['VaR']/1e6:7.1f}  TVaR {o['TVaR']/1e6:7.2f}  "
                      f"sum alloc {A.sum():7.2f}  standalone sum {sa.sum():7.1f}", flush=True)
                show = [0, 1, n // 2 - 1, n // 2, n - 2, n - 1]
                print("     country      " + " ".join(f"{i+1:>7d}" for i in show), flush=True)
                print("     allocation   " + " ".join(f"{A[i]:7.2f}" for i in show), flush=True)
                print("     standalone   " + " ".join(f"{sa[i]:7.2f}" for i in show), flush=True)
                print("     alloc/stand. " + " ".join(f"{A[i]/sa[i]:7.3f}" for i in show), flush=True)

"""
Paper 1, Section 5.10 on real data: shock rates for a six-country Central Asian earthquake pool, fitted by exact
likelihood to annual payout records built from the USGS ComCat catalogue (M >= 5, 1973-2025).

Run:  python3 -I usgs_fit.py data/usgs/usgs_centralasia_M5_1973_2025.csv   (the catalogue is untrusted data; this
script adds only the project directory to sys.path).

Proxy parametric trigger (the bond's own trigger is not public).  Each country has 5-7 exposure cities.  For an
event of magnitude M at hypocentral distance R from a city, the shaking index is S = M - 2 log10(max(R, 10 km)/10 km);
the event pays a country k = clip(floor((S_max - t1)/0.5) + 1, 0, 4) quarter steps, S_max over its cities, and the
annual record is the capped sum.  One threshold t1 for all countries is set so that Kyrgyzstan and Tajikistan pay
in about 3.9% of years, the ADB model's per-country annual earthquake attachment probability (brief Table: 3.883% and 3.925%).  Explosions are excluded.

Model fitted to the annual records only (no event attribution): per country, compound Poisson with total rate
Lambda_c and a common step mix w; dependence by fatal shocks on bordering pairs (rate mu_b each) and on
mutually-bordering triples (mu_t each), optionally a pool-wide shock (mu_p).  Stage 1 fits the marginals,
stage 2 the dependence with the marginals fixed (inference functions for margins).  Each year's likelihood is one
MPS entry.  The event-level catalogue, which the fit does not see, is then used to check the fitted model's
predicted numbers of multi-country trigger events.
"""
import sys, os, csv, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar
from tn_full import GMPS, shift
import cross_peril
from cross_peril import apply_shock
D, C = 5, 4

COUNTRIES = ["Turkmenistan", "Afghanistan", "Uzbekistan", "Tajikistan", "Kyrgyzstan", "Kazakhstan"]   # border chain
CITIES = {
    "Turkmenistan": [(37.95, 58.38), (39.08, 63.58), (37.60, 61.83), (39.51, 54.37), (41.84, 59.97)],
    "Afghanistan": [(34.53, 69.17), (34.35, 62.20), (36.71, 67.11), (31.61, 65.71), (36.73, 68.86), (37.12, 70.58), (34.43, 70.45)],
    "Uzbekistan": [(41.30, 69.24), (39.65, 66.96), (41.00, 71.67), (40.78, 72.34), (40.38, 71.79), (39.77, 64.42), (42.46, 59.60)],
    "Tajikistan": [(38.56, 68.79), (40.28, 69.62), (37.91, 69.78), (37.84, 68.78), (37.49, 71.55), (39.91, 69.00)],
    "Kyrgyzstan": [(42.87, 74.59), (40.53, 72.80), (40.93, 73.00), (42.49, 78.39), (41.43, 75.99), (42.52, 72.24)],
    "Kazakhstan": [(43.24, 76.89), (51.17, 71.43), (42.32, 69.59), (42.90, 71.37), (45.02, 78.37), (43.65, 51.17)],
}
BORDERS = [("Turkmenistan", "Afghanistan"), ("Turkmenistan", "Uzbekistan"), ("Turkmenistan", "Kazakhstan"),
           ("Afghanistan", "Uzbekistan"), ("Afghanistan", "Tajikistan"), ("Uzbekistan", "Tajikistan"),
           ("Uzbekistan", "Kyrgyzstan"), ("Uzbekistan", "Kazakhstan"), ("Tajikistan", "Kyrgyzstan"), ("Kyrgyzstan", "Kazakhstan")]
TRIPLES = [("Turkmenistan", "Afghanistan", "Uzbekistan"), ("Turkmenistan", "Uzbekistan", "Kazakhstan"),
           ("Afghanistan", "Uzbekistan", "Tajikistan"), ("Uzbekistan", "Tajikistan", "Kyrgyzstan"),
           ("Uzbekistan", "Kyrgyzstan", "Kazakhstan")]          # every mutually-bordering triple in BORDERS
IDX = {c: i for i, c in enumerate(COUNTRIES)}
YEARS = list(range(1973, 2026))

def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2); dl = math.radians(lon2 - lon1); dp = p2 - p1
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))

def load(path):
    ev = []
    for r in csv.DictReader(open(path)):
        if r["type"] != "earthquake": continue
        ev.append((int(r["time"][:4]), float(r["latitude"]), float(r["longitude"]), float(r["depth"] or 0), float(r["mag"]), r["place"]))
    return ev

def smax(ev):
    """[events x countries] maximum shaking index over each country's cities."""
    S = np.full((len(ev), len(COUNTRIES)), -9.0)
    for e, (yr, la, lo, dep, M, _) in enumerate(ev):
        for c in COUNTRIES:
            R = min(math.hypot(haversine(la, lo, cla, clo), dep) for cla, clo in CITIES[c])
            S[e, IDX[c]] = M - 2 * math.log10(max(R, 10.0) / 10.0)
    return S

def steps(S, t1): return np.clip(np.floor((S - t1) / 0.5) + 1, 0, 4).astype(int)

def annual(ev, K):
    X = np.zeros((len(YEARS), len(COUNTRIES)), int)
    for e, (yr, *_rest) in enumerate(ev): X[yr - YEARS[0]] += K[e]
    return np.minimum(X, C)

# ------------------------------------------------------------------ model
def Mmix(w): return sum(w[k - 1] * shift(D, k) for k in range(1, 5))

def shocks(theta, with_pool):
    mu_b, mu_t = theta[0], theta[1]; mu_p = theta[2] if with_pool else 0.0; out = []
    if mu_b > 0: out += [([IDX[a], IDX[b]], mu_b) for a, b in BORDERS]
    if mu_t > 0: out += [([IDX[c] for c in t], mu_t) for t in TRIPLES]
    if mu_p > 0: out.append((list(range(len(COUNTRIES))), mu_p))
    return out

def build(Lam, w, theta, with_pool=False):
    n = len(COUNTRIES); sh = shocks(theta, with_pool); own = np.array(Lam, float).copy()
    for S, r in sh:
        for i in S: own[i] -= r
    if (own <= 0).any(): return None
    M = Mmix(w); psi = GMPS([D] * n); cross_peril.T = 1.0
    for i in range(n): psi.apply_local(i, expm(own[i] * (M - np.eye(D))))
    for S, r in sh: apply_shock(psi, sorted(S), r, 1.0, [M] * n, 1e-15)
    return psi

def entries(psi, X):
    v = np.ones((len(X), 1))
    for s, A in enumerate(psi.A): v = np.einsum("tl,tlr->tr", v, A[:, X[:, s], :].transpose(1, 0, 2))
    return v[:, 0]

def marginal_pmf(Lam, w): return expm(Lam * (Mmix(w) - np.eye(D)))[:, 0]

def fit_marginals(X):
    n = X.shape[1]
    def nll(x):
        Lam = np.exp(x[:n]); z = np.append(x[n:], 0.0); w = np.exp(z) / np.exp(z).sum()
        return -sum(np.log(max(marginal_pmf(Lam[i], w)[X[t, i]], 1e-300)) for i in range(n) for t in range(len(X)))
    x0 = np.concatenate([np.log(np.maximum((X > 0).mean(0), 0.01)), np.zeros(3)])
    res = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-6, fatol=1e-9))
    Lam = np.exp(res.x[:n]); z = np.append(res.x[n:], 0.0); return Lam, np.exp(z) / np.exp(z).sum(), -res.fun

def loglik(theta, Lam, w, X, with_pool=False):
    psi = build(Lam, w, theta, with_pool)
    if psi is None: return -1e12
    return np.log(np.maximum(entries(psi, X), 1e-300)).sum()

def fit_dependence(Lam, w, X, free, with_pool=False):
    """free: indices of theta (0 = border, 1 = triple, 2 = pool) estimated; others fixed at 0."""
    k = 3 if with_pool else 2
    def unpack(x):
        th = np.zeros(k); th[list(free)] = np.exp(x); return th
    best = None
    for start in (1e-3, 3e-3, 1e-2):
        res = minimize(lambda x: -loglik(unpack(x), Lam, w, X, with_pool), np.log(np.full(len(free), start)),
                       method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-5, fatol=1e-9))
        if best is None or res.fun < best.fun: best = res
    return unpack(best.x), -best.fun

def profile_ci(theta, j, Lam, w, X, ll_hat, with_pool=False, level=1.92):
    """profile-likelihood 95% interval for theta_j (other free components re-optimised)."""
    others = [i for i in range(len(theta)) if i != j and theta[i] > 0]
    def prof(v):
        def nll(x):
            th = theta.copy(); th[j] = v; th[others] = np.exp(x); return -loglik(th, Lam, w, X, with_pool)
        if not others: th = theta.copy(); th[j] = v; return loglik(th, Lam, w, X, with_pool)
        r = minimize(nll, np.log(theta[others]), method="Nelder-Mead", options=dict(maxiter=500, xatol=1e-4)); return -r.fun
    grid = np.concatenate([[0.0], np.geomspace(max(theta[j], 1e-4) / 30, max(theta[j], 1e-4) * 30, 41)])
    ll = np.array([prof(v) for v in grid]); ok = grid[ll >= ll_hat - level]
    return ok.min(), ok.max()

if __name__ == "__main__":
    ev = load(sys.argv[1]); print(f"{len(ev)} earthquakes (explosions excluded), {YEARS[0]}-{YEARS[-1]}, {len(YEARS)} years", flush=True)
    S = smax(ev)
    t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(S, t))[:, [3, 4]].astype(bool).mean() - 0.039))
    K = steps(S, t1); X = annual(ev, K)
    print(f"threshold t1 = {t1:.2f}: annual trigger frequency by country: " +
          ", ".join(f"{c[:3]} {f:.3f}" for c, f in zip(COUNTRIES, (X > 0).mean(0))), flush=True)
    trig = K > 0; multi = [(e, np.nonzero(trig[e])[0]) for e in range(len(ev)) if trig[e].sum() >= 2]
    print(f"trigger events: {int((trig.sum(1) >= 1).sum())}; hitting 2+ countries: {len(multi)}; 3+: "
          f"{sum(len(s) >= 3 for _, s in multi)}", flush=True)
    for e, s in multi[:40]:
        yr, la, lo, dep, M, place = ev[e]
        print(f"   {yr} M{M:.1f} depth {dep:.0f} km  {place[:45]:45s} -> " + ", ".join(COUNTRIES[i][:3] for i in s), flush=True)
    yrs2 = int(((X > 0).sum(1) >= 2).sum()); print(f"years with 2+ countries paying: {yrs2} of {len(YEARS)}", flush=True)

    Lam, w, llm = fit_marginals(X)
    print(f"\nstage 1 (marginals): step mix w = {np.round(w, 3)}; total rates = " + ", ".join(f"{c[:3]} {l:.4f}" for c, l in zip(COUNTRIES, Lam)), flush=True)
    rows = []
    ll0 = loglik(np.zeros(2), Lam, w, X); rows.append(("independent", np.zeros(3), ll0, 0))
    th, ll = fit_dependence(Lam, w, X, [0]); rows.append(("bordering pairs", np.append(th, 0), ll, 1))
    th2, ll2 = fit_dependence(Lam, w, X, [0, 1]); rows.append(("pairs + triples", np.append(th2, 0), ll2, 2))
    th3, ll3 = fit_dependence(Lam, w, X, [0, 1, 2], with_pool=True); rows.append(("pairs + triples + pool", th3, ll3, 3))
    print("\nstage 2 (dependence, exact likelihood of the 53 annual joint records):", flush=True)
    for name, th, ll, k in rows:
        print(f"  {name:24s} log-lik {ll:9.3f}  AIC {2*k - 2*ll:8.2f}  mu_border {th[0]:.4f}  mu_triple {th[1]:.4f}  mu_pool {th[2]:.4f}", flush=True)
    best = min(rows, key=lambda r: 2 * r[3] - 2 * r[2]); print(f"  lowest AIC: {best[0]}", flush=True)
    if best[3] >= 1:
        pool = best[3] == 3; thb = best[1][:3] if pool else best[1][:2]
        for j, nm in enumerate(["border", "triple", "pool"][:len(thb)]):
            if thb[j] > 0:
                lo, hi = profile_ci(thb.copy(), j, Lam, w, X, best[2], with_pool=pool)
                print(f"  profile 95% interval for mu_{nm}: [{lo:.4f}, {hi:.4f}]", flush=True)
    # check against the event-level catalogue the fit did not see
    th = best[1]; years = len(YEARS)
    pred_pairs = years * th[0] * len(BORDERS); pred_trip = years * th[1] * len(TRIPLES); pred_pool = years * th[2]
    obs2 = sum(len(s) == 2 for _, s in multi); obs3 = sum(len(s) >= 3 for _, s in multi)
    obs_border = sum(len(s) == 2 and (COUNTRIES[s[0]], COUNTRIES[s[1]]) in BORDERS for _, s in multi)
    print(f"\nevent-level check ({years} years): predicted shared events hitting a bordering pair {pred_pairs:.1f}, "
          f"a triple {pred_trip:.1f}, all six {pred_pool:.1f}; observed events hitting exactly 2 countries {obs2} "
          f"({obs_border} of them bordering), 3+ countries {obs3}", flush=True)
    for name, th_, ll, k in rows:
        psi = build(Lam, w, th_[:3] if k == 3 else th_[:2], with_pool=(k == 3))
        # P(>= 2 countries pay in a year) under each fitted model vs empirical
        v = np.zeros((1, 1)); v[0, 0] = 1
        for A in psi.A:
            Sx = v.shape[1]; new = np.zeros((A.shape[2], Sx + 1))
            new[:, :Sx] += A[:, 0, :].T @ v; new[:, 1:] += A[:, 1:, :].sum(1).T @ v; v = new
        p = v[0]
        print(f"  {name:24s} P(>=2 countries pay in a year) {p[2:].sum():.4f}  P(>=3) {p[3:].sum():.4f}", flush=True)
    print(f"  empirical                P(>=2 countries pay in a year) {yrs2/years:.4f}  P(>=3) {((X > 0).sum(1) >= 3).mean():.4f}", flush=True)

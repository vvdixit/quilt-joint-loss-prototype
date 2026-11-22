"""
Paper 1: shocks that link different perils in different countries, and shocks hitting more than two countries.

Units are country-peril sites [eq_1, rain_1, eq_2, rain_2, ...] (eq: 5 quarter-step levels, rain: trigger 0/1).
A shock is (hit set S of units, rate r, hit probability p).  p = 1 is fatal: every hit unit moves (eq by the
country's size mix M_i, rain to triggered).  p < 1 is not-necessarily-fatal: each hit unit is affected
independently with probability p (footprint uncertainty).  Each unit's own-event rate is its ADB base rate minus
the shocks' contributions, so every unit's marginal distribution is the ADB base case in every configuration:
only the dependence changes.

Shock families (rates per year, base scenario):
  pairs   within-peril pairwise events of the ADB model, split across partners (Paper 1, Section 2.1)
  cross   cross-peril pairs: eq of country i with rain of country j != i, total 0.002 per unit, split over partners
  region  windows of three neighbouring countries: regional quake (eq units, 0.001), regional storm (rain units,
          0.002), compound event (eq and rain units of all three, 0.0005)
  pool    pool-wide climate year hitting every rain unit with probability 0.5 (rate 0.001): not fatal
A fatal shock is an exact MPO of bond <= c_max + 1 = 5 on the sites between its first and last hit unit
(Theorem 2 with unequal caps); the non-fatal one is a truncated Poisson series of product operators.
"""
import numpy as np, itertools, math, time, sys
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.linalg import expm
from tn_full import GMPS, shift
from latent_poly import _compress
from adb_model import compound_poisson_rates, TAILS, COND, Q_RAIN
T = 3.0
EQ_U, RAIN_U = 7, 4                     # loss per eq quarter step (17.5m) and per rain trigger (10m), units of 2.5m

def base(n):
    Ls, ws = [], []
    for i in range(n):
        L, lam = compound_poisson_rates(TAILS["KGZ"] if i % 2 == 0 else TAILS["TJK"]); Ls.append(L); ws.append(lam / L)
    c = 0.5 * (COND["TJK|KGZ"] * Ls[0] + COND["KGZ|TJK"] * Ls[1 % n])
    mu = -math.log(1 - Q_RAIN); cr = 0.25 * mu
    X = []
    for i in range(n):
        X.append(sum(ws[i][k - 1] * shift(5, k) for k in range(1, 5))); X.append(shift(2, 1))
    total = np.array([v for i in range(n) for v in (Ls[i], mu)])
    return X, total, c, cr

def shocks(n, families):
    _, _, c, cr = base(n); out = []
    eq = lambda i: 2 * i; rn = lambda i: 2 * i + 1
    if "pairs" in families:
        for i, j in itertools.combinations(range(n), 2):
            out.append(([eq(i), eq(j)], c / (n - 1), 1.0)); out.append(([rn(i), rn(j)], cr / (n - 1), 1.0))
    if "cross" in families:
        for i in range(n):
            for j in range(n):
                if i != j: out.append(([eq(i), rn(j)], 0.002 / (n - 1), 1.0))
    if "region" in families:
        for a in range(n - 2):
            w = range(a, a + 3)
            out.append(([eq(i) for i in w], 0.001, 1.0))
            out.append(([rn(i) for i in w], 0.002, 1.0))
            out.append((sorted([eq(i) for i in w] + [rn(i) for i in w]), 0.0005, 1.0))
    if "pool" in families:
        out.append(([rn(i) for i in range(n)], 0.001, 0.5))
    return out

def own_rates(n, sh):
    X, total, _, _ = base(n); own = total.copy()
    for S, r, p in sh:
        for u in S: own[u] -= p * r
    assert (own > 0).all(), own
    return X, own

# ------------------------------------------------------------------ MPS
def apply_shock(psi, S, r, p, X, tol=None):
    dims = psi.dims; a, b = min(S), max(S); lt = T * r
    if p == 1.0:
        cmax = max(dims[u] - 1 for u in S); K = cmax + 1
        pi = [math.exp(-lt) * lt ** k / math.factorial(k) for k in range(K - 1)]; pi.append(1 - sum(pi))
        op = lambda u, k: np.linalg.matrix_power(X[u], min(k, dims[u] - 1))
    else:
        K = 1                                           # stop once the next Poisson term is below 1e-18
        while K <= lt or math.exp(-lt) * lt ** K / math.factorial(K) > 1e-18: K += 1
        pi = [math.exp(-lt) * lt ** k / math.factorial(k) for k in range(K)]
        A = {u: (1 - p) * np.eye(dims[u]) + p * X[u] for u in S}
        op = lambda u, k: np.linalg.matrix_power(A[u], k)
    for s in range(a, b + 1):
        d = dims[s]; W = np.array([op(s, k) if s in S else np.eye(d) for k in range(K)])     # [k, o, i]
        M = psi.A[s]; l, _, rr = M.shape
        if s == a:   B = np.einsum("koi,lir->lokr", W * np.array(pi)[:, None, None], M).reshape(l, d, K * rr)
        elif s == b: B = np.einsum("koi,lir->klor", W, M).reshape(K * l, d, rr)
        else:        B = np.einsum("koi,lir,kq->klo qr".replace(" ", ""), W, M, np.eye(K)).reshape(K * l, d, K * rr)
        psi.A[s] = B
    if tol: _compress(psi, tol)

def build(n, families, tol=1e-15, exact=False):
    sh = shocks(n, families); X, own = own_rates(n, sh)
    psi = GMPS([5, 2] * n)
    for u in range(2 * n): psi.apply_local(u, expm(T * own[u] * (X[u] - np.eye(X[u].shape[0]))))
    chi_peak = 1
    for S, r, p in sh:
        apply_shock(psi, S, r, p, X, None if exact else tol); chi_peak = max(chi_peak, psi.max_bond)
    return psi, chi_peak

def exact_bound(n, families):
    """Corollary 1/2: max over cuts of the product of (c_max(S) + 1) over fatal shocks straddling the cut."""
    dims = [5, 2] * n; best = 1
    for cut in range(1, 2 * n):
        b = 1
        for S, r, p in shocks(n, families):
            if min(S) < cut <= max(S): b *= (max(dims[u] - 1 for u in S) + 1) if p == 1.0 else float("inf")
        best = max(best, b)
    return best

def merge_countries(psi):
    """contract each (eq_i, rain_i) pair into one 10-level country site, index 2a + r."""
    out = []
    for i in range(0, psi.n, 2):
        A, B = psi.A[i], psi.A[i + 1]
        out.append(np.einsum("lam,mbr->labr", A, B).reshape(A.shape[0], 10, B.shape[2]))
    return out

STATE = [(a, r) for a in range(5) for r in range(2)]
def count_dist(sites, f):
    v = np.ones((1, 1))
    ind = np.array([f(a, r) for a, r in STATE], dtype=int)
    for A in sites:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + 1))
        for x, k in enumerate(ind): new[:, k:k + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    return v[0]

def loss_dist(sites):
    v = np.ones((1, 1)); loss = [EQ_U * a + RAIN_U * r for a, r in STATE]
    for A in sites:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + max(loss)))
        for x, k in enumerate(loss): new[:, k:k + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    return v[0]

def targets(psi):
    s = merge_countries(psi); n = len(s)
    pay = count_dist(s, lambda a, r: int(a > 0 or r > 0)); both = count_dist(s, lambda a, r: int(a > 0 and r > 0))
    exh = count_dist(s, lambda a, r: int(a == 4 and r == 1)); L = loss_dist(s); units = np.arange(len(L))
    thr = n * 8                                         # 20m per country, about 4x the expected loss
    return dict(pay3=pay[3:].sum(), both2=both[2:].sum(), exh1=exh[1:].sum(), EL=(units * L).sum() * 2.5e6,
                exceed=L[units > thr].sum(), mass=L.sum())

# ------------------------------------------------------------------ dense reference
def dense(n, families):
    sh = shocks(n, families); X, own = own_rates(n, sh); dims = [5, 2] * n; N = int(np.prod(dims))
    def kron_list(L):
        out = sp.identity(1, format="csr")
        for M in L: out = sp.kron(out, sp.csr_matrix(M), format="csr")
        return out
    G = sp.csr_matrix((N, N))
    for u in range(2 * n): G = G + own[u] * (kron_list([X[v] if v == u else np.eye(dims[v]) for v in range(2 * n)]) - sp.identity(N))
    for S, r, p in sh:
        ops = [((1 - p) * np.eye(dims[v]) + p * X[v]) if v in S else np.eye(dims[v]) for v in range(2 * n)]
        G = G + r * (kron_list(ops) - sp.identity(N))
    e0 = np.zeros(N); e0[0] = 1
    return expm_multiply(T * G, e0).reshape(dims)

def to_dense(psi):
    full = psi.A[0]
    for A in psi.A[1:]: full = np.tensordot(full, A, axes=([-1], [0]))
    return full[0, ..., 0]

CONFIGS = [("independent", []), ("ADB pairs", ["pairs"]), ("+ cross-peril pairs", ["pairs", "cross"]),
           ("+ regional events", ["pairs", "cross", "region"]), ("+ pool-wide climate year", ["pairs", "cross", "region", "pool"])]

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("validate", "all"):
        print("validation against dense exp(TG): max |MPS - dense| over the full joint distribution", flush=True)
        for n in (3, 4, 5):
            for name, fam in CONFIGS[1:]:
                d = dense(n, fam); psi, _ = build(n, fam)
                print(f"  n={n} {name:26s} {np.abs(to_dense(psi) - d).max():.1e}   chi={psi.max_bond}", flush=True)
        n = 5; fam = ["region"]; psi, _ = build(n, fam, exact=True)
        print(f"  n={n} regional events only, exact MPO (no truncation): max |diff| {np.abs(to_dense(psi) - dense(n, fam)).max():.1e}, "
              f"bond {psi.max_bond}", flush=True)
    if part in ("effects", "all"):
        for n in (10,):
            print(f"\nn = {n} countries ({2*n} units); every unit's marginal is the ADB base case in every row", flush=True)
            print(f"{'dependence':>26s} {'bond':>5s} {'peak':>5s} {'time':>7s} {'P(>=3 pay)':>11s} {'P(>=2 both perils)':>18s} "
                  f"{'P(>=1 exhausted)':>16s} {'P(L > 20m n)':>13s} {'E[L] (USD m)':>12s}", flush=True)
            for name, fam in CONFIGS:
                t0 = time.time(); psi, peak = build(n, fam); r = targets(psi); dt = time.time() - t0
                print(f"{name:>26s} {psi.max_bond:5d} {peak:5d} {dt:6.1f}s {r['pay3']:11.4e} {r['both2']:18.4e} "
                      f"{r['exh1']:16.4e} {r['exceed']:13.4e} {r['EL']/1e6:12.3f}", flush=True)
    if part in ("local", "all"):
        print("\nregional events (and the pool-wide year) only, no all-pairs terms: exact bound vs compressed bond", flush=True)
        for n in (10, 30, 100, 300):
            t0 = time.time(); psi, _ = build(n, ["region"], tol=1e-13); r = targets(psi); dt = time.time() - t0
            t1 = time.time(); psi2, _ = build(n, ["region", "pool"], tol=1e-13); r2 = targets(psi2); dt2 = time.time() - t1
            print(f"  n={n:4d}: regional exact bound {exact_bound(n, ['region'])}, compressed (1e-13) {psi.max_bond}, {dt:.2f} s, "
                  f"P(>=2 both perils) {r['both2']:.3e};  + pool-wide year: bond {psi2.max_bond}, {dt2:.2f} s, "
                  f"P(>=2 both perils) {r2['both2']:.3e}", flush=True)
    if part == "effects30":
        n = 30
        print(f"\nn = {n} countries ({2*n} units), cutoff 1e-13; every unit's marginal is the ADB base case in every row", flush=True)
        print(f"{'dependence':>26s} {'bond':>5s} {'peak':>5s} {'time':>7s} {'P(>=3 pay)':>11s} {'P(>=2 both perils)':>18s} "
              f"{'P(>=1 exhausted)':>16s} {'P(L > 20m n)':>13s} {'E[L] (USD m)':>12s}", flush=True)
        for name, fam in CONFIGS:
            t0 = time.time(); psi, peak = build(n, fam, tol=1e-13); r = targets(psi); dt = time.time() - t0
            print(f"{name:>26s} {psi.max_bond:5d} {peak:5d} {dt:6.1f}s {r['pay3']:11.4e} {r['both2']:18.4e} "
                  f"{r['exh1']:16.4e} {r['exceed']:13.4e} {r['EL']/1e6:12.3f}", flush=True)

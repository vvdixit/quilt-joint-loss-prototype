"""
Exact MPS solver for the FULL ADB model (earthquake + precipitation) extended to n countries.
Sites: [eq_1, rain_1, eq_2, rain_2, ...]; eq site dim 5 (quarter steps 0..4), rain site dim 2 (trigger 0/1).
Gates (all commuting capped shifts):
  eq own  : exp(T*(Lambda_i - (n-1) c) (M_i - I))            rain own : exp(T*(mu_i - (n-1) cr) (R - I))
  eq pair : exp(T* c (M_i x M_j - I))                        rain pair: exp(T* cr (R x R - I))
with T = term length in years (caps are consistent across years, so the term state is exp(T G)|0>).
Targets by transfer-matrix contraction over the loss lattice (units of 2.5m).
"""
import numpy as np, itertools, time
from scipy.linalg import expm
from adb_model import compound_poisson_rates, TAILS, COND, Q_RAIN, SCENARIOS, REFERENCE, PRINCIPAL, TARGET_NAMES
from latent_poly import _compress

def shift(d, k):
    T = np.zeros((d, d))
    for a in range(d): T[min(a + k, d - 1), a] = 1
    return T

class GMPS:
    def __init__(self, dims):
        self.dims = list(dims); self.n = len(dims)
        self.A = [np.zeros((1, d, 1)) for d in dims]
        for a in self.A: a[0, 0, 0] = 1.0
    @property
    def max_bond(self): return max(a.shape[2] for a in self.A)
    def apply_local(self, s, M): self.A[s] = np.einsum("xy,lyr->lxr", M, self.A[s])
    def apply_pair(self, i, j, P):
        di, dj = self.dims[i], self.dims[j]
        P4 = P.reshape(di, dj, di, dj).transpose(0, 2, 1, 3).reshape(di * di, dj * dj)
        U, s, Vt = np.linalg.svd(P4, full_matrices=False); keep = s > 1e-14
        U, s, Vt = U[:, keep], s[keep], Vt[keep]; r = len(s)
        Wi = (U * np.sqrt(s)).reshape(di, di, r); Wj = (np.sqrt(s)[:, None] * Vt).reshape(r, dj, dj)
        A = self.A[i]; self.A[i] = np.einsum("oir,lis->lors", Wi, A).reshape(A.shape[0], di, A.shape[2] * r)
        for m in range(i + 1, j):
            A = self.A[m]; l, d, rr = A.shape
            self.A[m] = np.einsum("lxr,pq->plxqr", A, np.eye(r)).reshape(r * l, d, r * rr)
        A = self.A[j]; self.A[j] = np.einsum("roi,lis->rlos", Wj, A).reshape(A.shape[0] * r, dj, A.shape[2])
    def compress(self, tol): _compress(self, tol)

def build(n, sc, years=3, tol=1e-13, split=True):
    """n countries, scenario dict as in adb_model.SCENARIOS (m, rain_mult, rain_share, eq_lim, rain_lim)."""
    Ls, ws = [], []
    for i in range(n):
        L, lam = compound_poisson_rates(TAILS["KGZ"] if i % 2 == 0 else TAILS["TJK"]); Ls.append(L); ws.append(lam / L)
    c = sc["m"] * 0.5 * (COND["TJK|KGZ"] * Ls[0] + COND["KGZ|TJK"] * Ls[1 % n if n > 1 else 0])
    mu = -np.log(1 - Q_RAIN) * sc["rain_mult"]; cr = sc["rain_share"] * mu
    if split and n > 2: c, cr = c / (n - 1), cr / (n - 1)       # keep each country's total shared rate = bilateral base case
    Ms = [sum(w[k - 1] * shift(5, k) for k in range(1, 5)) for w in ws]; R = shift(2, 1)
    psi = GMPS([5, 2] * n)
    for i in range(n):
        psi.apply_local(2 * i, expm(years * (Ls[i] - (n - 1) * c) * (Ms[i] - np.eye(5))))
        psi.apply_local(2 * i + 1, expm(years * (mu - (n - 1) * cr) * (R - np.eye(2))))
    for i, j in itertools.combinations(range(n), 2):
        if c > 0:  psi.apply_pair(2 * i, 2 * j, expm(years * c * (np.kron(Ms[i], Ms[j]) - np.eye(25)))); psi.compress(tol)
        if cr > 0: psi.apply_pair(2 * i + 1, 2 * j + 1, expm(years * cr * (np.kron(R, R) - np.eye(4)))); psi.compress(tol)
    return psi

def targets(psi, n, sc, unit=2.5e6):
    eq_u = int(round(sc["eq_lim"] / 4 / unit)); rain_u = int(round(sc["rain_lim"] / unit)); T_u = int(round(PRINCIPAL / unit))
    full_u = 4 * eq_u + rain_u
    # transfer over (bond, total loss units, count of paying countries, flag pending) -- flag = country's eq part > 0
    # state tensor v[bond, S, cnt, f]; S up to n*full_u, cnt 0..n, f 0/1
    Smax = n * full_u
    v = np.zeros((1, Smax + 1, n + 1, 2)); v[0, 0, 0, 0] = 1.0
    nexh = np.zeros((1, n + 1)); nexh[0, 0] = 1.0        # exhausted-country count (eq=4 and rain=1)
    exh_flag = np.zeros((1, n + 1, 2)); exh_flag[0, 0, 0] = 1.0
    for s in range(psi.n):
        A = psi.A[s]; l, d, r = A.shape
        if s % 2 == 0:                                      # eq site: add eq loss, set flag (a>0), remember a==4
            new = np.zeros((r, Smax + 1, n + 1, 2)); newx = np.zeros((r, n + 1, 2))
            for a in range(5):
                M = A[:, a, :]                              # (l, r)
                sh = a * eq_u
                # loss shift
                src = v[:, :Smax + 1 - sh, :, 0] + v[:, :Smax + 1 - sh, :, 1]   # flag resets per country at eq site
                new[:, sh:, :, 1 if a > 0 else 0] += np.einsum("lsc,lr->rsc", src, M)
                e = exh_flag[:, :, 0] + exh_flag[:, :, 1]
                newx[:, :, 1 if a == 4 else 0] += np.einsum("lc,lr->rc", e, M)
            v, exh_flag = new, newx
        else:                                               # rain site: add rain loss, count paying, count exhausted
            new = np.zeros((r, Smax + 1, n + 1, 2)); newx = np.zeros((r, n + 1, 2))
            for rr in range(2):
                M = A[:, rr, :]; sh = rr * rain_u
                for f in range(2):
                    paid = 1 if (f or rr) else 0
                    src = v[:, :Smax + 1 - sh, :, f]
                    if paid: new[:, sh:, 1:, 0] += np.einsum("lsc,lr->rsc", src[:, :, :n], M)
                    else:    new[:, sh:, :, 0] += np.einsum("lsc,lr->rsc", src, M)
                for f in range(2):
                    ex = 1 if (f and rr) else 0
                    if ex: newx[:, 1:, 0] += np.einsum("lc,lr->rc", exh_flag[:, :n, f], M)
                    else:  newx[:, :, 0] += np.einsum("lc,lr->rc", exh_flag[:, :, f], M)
            v, exh_flag = new, newx
    dist = v[0].sum(axis=(1, 2)) if False else v[0]           # [S, cnt, f]
    pS = dist.sum(axis=(1, 2)); pcnt = dist.sum(axis=(0, 2)); pexh = exh_flag[0].sum(1)
    S = np.arange(Smax + 1) * unit
    return dict(EL=(pS * S).sum(), both_pay=pcnt[n:].sum() if n == 2 else pcnt[n:].sum(), exceed=pS[S > PRINCIPAL].sum(),
                stop=(pS * np.maximum(S - PRINCIPAL, 0)).sum(), all_exh=pexh[n], pcnt=pcnt, pS=pS, chi=psi.max_bond)

if __name__ == "__main__":
    print("=== full two-peril model, n=2: MPS vs ADB reference (Table 5) ===")
    for name, sc in SCENARIOS.items():
        t0 = time.time(); psi = build(2, sc); r = targets(psi, 2, sc); dt = time.time() - t0
        est = [r["EL"], r["both_pay"], r["exceed"], r["stop"], r["all_exh"]]; ref = REFERENCE[name]
        print(f"{name:17s} chi={r['chi']:2d} {dt:5.2f}s  " + "  ".join(f"{e:.4e}/{v:.4e}" for e, v in zip(est, ref)))
    print("\n=== full two-peril model, n countries, base scenario ===")
    print(f"{'n':>3s} {'sites':>5s} {'chi':>4s} {'time':>7s} {'E[L] (USD)':>14s} {'P(all pay)':>11s} {'P(L > n*40m)':>13s} {'P(all exhausted)':>17s}")
    sc = SCENARIOS["adb-base"]
    for n in (2, 3, 4, 6, 8, 12):
        t0 = time.time(); psi = build(n, sc); r = targets(psi, n, sc); dt = time.time() - t0
        S = np.arange(len(r["pS"])) * 2.5e6
        print(f"{n:3d} {2*n:5d} {r['chi']:4d} {dt:6.2f}s {r['EL']:14,.0f} {r['pcnt'][n]:11.4e} {r['pS'][S > n*40e6].sum():13.4e} {r['all_exh']:17.4e}", flush=True)

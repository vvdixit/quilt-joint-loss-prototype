"""
Paper 2: exact default contagion for a heterogeneous 125-name portfolio.

Name i (alive 0 / defaulted 1) defaults at rate
    lambda_i(x) = lambda_i [ 1 + beta_s * (defaulted others in i's sector) / (|sector| - 1)
                               + beta_m * (defaulted others in the portfolio) / (n - 1) ],
lambda_i the CDS-implied intensity of credit_mo.portfolio() (sector-major order, 10 sectors x 3 regions).
Matrix-analytic contagion models need the full 2^n state space (about 15 names) or exchangeable names within
groups (Herbertsson & Rootzen 2008; Frey & Backhaus 2008); with heterogeneous names neither applies at n = 125.

Method: the generator is a sum of one-body terms and, for each sector and for the market, a pair sum
sum_{i != j in g} A_i B_j, each an automaton MPO of bond 4.  P = I + G / Lam is their block-diagonal sum,
compressed.  Exact time evolution (no splitting) by uniformisation in Horner form, MPS compressed at tau.
Validation: dense enumeration at n = 12; Gillespie Monte Carlo at n = 125.
"""
import numpy as np, math, time, sys
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson
from tn_full import GMPS
from latent_poly import _compress
from credit_mo import portfolio, tranche_el, TRANCHES
D = 2
X = np.array([[0., 0.], [1., 1.]]); I2 = np.eye(2); Pd = np.diag([0., 1.])

def groups_of(sector, n, beta_s, beta_m):
    out = []
    if beta_s > 0:
        for s in range(sector.max() + 1):
            S = np.nonzero(sector == s)[0]
            if len(S) > 1: out.append((S, beta_s / (len(S) - 1)))
    if beta_m > 0: out.append((np.arange(n), beta_m / (n - 1)))
    return out

def lam_max(lam, sector, beta_s, beta_m):
    return float((lam * (1 + (beta_s if beta_s > 0 else 0) + beta_m)).sum())

def mpo_P(lam, sector, beta_s, beta_m, tol=1e-14):
    n = len(lam); Lam = lam_max(lam, sector, beta_s, beta_m); comps = []
    comps.append([I2[None, :, :, None].copy() for _ in range(n)])                       # identity
    W = []
    for s in range(n):                                                                  # one-body automaton
        w = np.zeros((2, D, D, 2)); w[0, :, :, 0] = I2; w[1, :, :, 1] = I2; w[0, :, :, 1] = lam[s] * (X - I2) / Lam
        W.append(w)
    W[0] = W[0][:1]; W[-1] = W[-1][..., 1:]; comps.append(W)
    for S, coef in groups_of(sector, n, beta_s, beta_m):                               # pair automata
        mem = np.zeros(n, bool); mem[S] = True; W = []
        for s in range(n):
            w = np.zeros((4, D, D, 4))
            for k in range(4): w[k, :, :, k] = I2
            if mem[s]:
                A = coef * lam[s] * (X - I2) / Lam
                w[0, :, :, 1] = A; w[0, :, :, 2] = Pd; w[1, :, :, 3] = Pd; w[2, :, :, 3] = A
            W.append(w)
        W[0] = W[0][:1]; W[-1] = W[-1][..., 3:]; comps.append(W)
    out = []                                                                           # block-diagonal sum
    for s in range(n):
        ws = [c[s] for c in comps]
        L = sum(w.shape[0] for w in ws) if s > 0 else 1; R = sum(w.shape[3] for w in ws) if s < n - 1 else 1
        B = np.zeros((L, D, D, R)); l = r = 0
        for w in ws:
            li = 0 if s == 0 else l; ri = 0 if s == n - 1 else r
            B[li:li + w.shape[0], :, :, ri:ri + w.shape[3]] += w
            if s > 0: l += w.shape[0]
            if s < n - 1: r += w.shape[3]
        out.append(B)
    m = GMPS([D * D] * n); m.A = [b.reshape(b.shape[0], D * D, b.shape[3]) for b in out]; _compress(m, tol)
    return [a.reshape(a.shape[0], D, D, a.shape[2]) for a in m.A], Lam

def apply_mpo(W, psi):
    out = GMPS([D] * psi.n)
    out.A = [np.einsum("loir,aib->laorb", w, a).reshape(w.shape[0] * a.shape[0], D, w.shape[3] * a.shape[2])
             for w, a in zip(W, psi.A)]
    return out

def mps_add(x, y, wy):
    n = x.n; out = GMPS([D] * n)
    for s in range(n):
        A, B = x.A[s], y.A[s]
        if s == 0: out.A[s] = np.concatenate([A, wy * B], axis=2)
        elif s == n - 1: out.A[s] = np.concatenate([A, B], axis=0)
        else:
            C = np.zeros((A.shape[0] + B.shape[0], D, A.shape[2] + B.shape[2]))
            C[:A.shape[0], :, :A.shape[2]] = A; C[A.shape[0]:, :, A.shape[2]:] = B; out.A[s] = C
    return out

def evolve(lam, sector, beta_s, beta_m, T, tau=1e-14, tail=1e-17, lam_step=4.0):
    """exp(T G) e0 in S steps of uniformised Horner form, each with mean Lam*dt <= lam_step, so intermediate
    magnitudes stay O(e^lam_step) and a relative cutoff does not erode small tails."""
    t0 = time.time(); W, Lam = mpo_P(lam, sector, beta_s, beta_m)
    S = max(1, int(math.ceil(Lam * T / lam_step))); l = Lam * T / S
    K = int(l) + 1                                         # stop once the next Poisson term is below `tail`
    while -l + K * math.log(l) - math.lgamma(K + 1) > math.log(tail): K += 1
    p = GMPS([D] * len(lam)); chi = 1
    for _ in range(S):
        q = p
        for k in range(K, 0, -1):
            q = mps_add(p, apply_mpo(W, q), l / k); _compress(q, tau); chi = max(chi, max(a.shape[2] for a in q.A))
        q.A[0] = q.A[0] * math.exp(-l); p = q
    return p, dict(chi=max(a.shape[2] for a in p.A), chi_peak=chi, mpo=max(w.shape[3] for w in W), K=K * S, time=time.time() - t0)

def count_dist(psi):
    v = np.ones((1, 1))
    for A in psi.A:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + 1))
        new[:, :S] += A[:, 0, :].T @ v; new[:, 1:] += A[:, 1, :].T @ v; v = new
    return v[0]

def dense_count(lam, sector, beta_s, beta_m, T):
    n = len(lam); Lam = lam_max(lam, sector, beta_s, beta_m)
    def kron_list(L):
        out = sp.identity(1, format="csr")
        for M in L: out = sp.kron(out, sp.csr_matrix(M), format="csr")
        return out
    G = sp.csr_matrix((2 ** n, 2 ** n))
    for i in range(n): G = G + kron_list([lam[i] * (X - I2) if k == i else I2 for k in range(n)])
    for S, coef in groups_of(sector, n, beta_s, beta_m):
        for i in S:
            for j in S:
                if i != j: G = G + kron_list([coef * lam[i] * (X - I2) if k == i else (Pd if k == j else I2) for k in range(n)])
    e0 = np.zeros(2 ** n); e0[0] = 1; p = expm_multiply(T * G, e0)
    cnt = np.array([bin(s).count("1") for s in range(2 ** n)])
    return np.bincount(cnt, weights=p, minlength=n + 1)

def gillespie(lam, sector, beta_s, beta_m, T, paths=200_000, seed=0, batch=50_000):
    rng = np.random.default_rng(seed); n = len(lam); counts = np.zeros(n + 1)
    secsize = np.bincount(sector)
    for _ in range(paths // batch):
        dead = np.zeros((batch, n), bool); t = np.zeros(batch); alive = np.ones(batch, bool)
        while alive.any():
            idx = np.nonzero(alive)[0]; dd = dead[idx]
            ds = np.zeros((len(idx), sector.max() + 1))
            for s in range(sector.max() + 1): ds[:, s] = dd[:, sector == s].sum(1)
            tot = dd.sum(1, keepdims=True)
            rate = lam[None, :] * (1 + beta_s * (ds[:, sector] - dd) / (secsize[sector] - 1)[None, :]
                                   + beta_m * (tot - dd) / (n - 1)) * (~dd)
            R = rate.sum(1); dt = rng.exponential(1 / np.maximum(R, 1e-300)); t[idx] += dt
            stop = (t[idx] > T) | (R <= 0); alive[idx[stop]] = False
            go = idx[~stop]
            if len(go) == 0: break
            cum = np.cumsum(rate[~stop], axis=1); u = rng.random(len(go)) * cum[:, -1]
            j = (cum < u[:, None]).sum(1); dead[go, j] = True
        counts += np.bincount(dead.sum(1), minlength=n + 1)
    return counts / paths

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    T = 5.0
    if part in ("validate", "all"):
        r12, s12, c12, l12 = portfolio(n_regions=2, n_sectors=2, n=12)
        for bs, bm in ((3.0, 0.0), (3.0, 2.0)):
            psi, info = evolve(l12, s12, bs, bm, T); e = count_dist(psi); d = dense_count(l12, s12, bs, bm, T)
            print(f"validation n=12, beta_sector={bs}, beta_market={bm}: max |MPS - dense| {np.abs(e - d).max():.1e}, bond {info['chi']}", flush=True)
    if part in ("main", "all"):
        region, sector, cell, lam = portfolio(); n = len(lam)
        print(f"\nn = {n} heterogeneous names, T = {T:.0f} years, cutoff 1e-14, steps with Lam*dt <= 4", flush=True)
        print(f"{'beta_s':>6s} {'beta_m':>6s} {'bond':>5s} {'peak':>5s} {'mpo':>4s} {'K':>4s} {'time':>7s} {'E[N]':>7s} "
              f"{'P(N>=5)':>9s} {'P(N>=10)':>9s} {'P(N>=20)':>9s} " + " ".join(f"{int(a*100)}-{int(d*100)}%" .rjust(8) for a, d in TRANCHES), flush=True)
        q = 1 - np.exp(-lam * T); d = np.zeros(n + 1); d[0] = 1
        for qi in q: d[1:] = d[1:] * (1 - qi) + d[:-1] * qi; d[0] *= 1 - qi
        res = {}
        for bs, bm in ((0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (2.0, 1.0), (5.0, 3.0)):
            psi, info = evolve(lam, sector, bs, bm, T); p = count_dist(psi); res[(bs, bm)] = p
            el = tranche_el(p, n); k = np.arange(n + 1)
            if bs == 0 and bm == 0:
                print(f"   (independent check vs exact Poisson-binomial: max |diff| {np.abs(p - d).max():.1e}; P(N>=20) {p[20:].sum():.4e} vs {d[20:].sum():.4e})", flush=True)
            print(f"{bs:6.1f} {bm:6.1f} {info['chi']:5d} {info['chi_peak']:5d} {info['mpo']:4d} {info['K']:4d} {info['time']:6.1f}s "
                  f"{(k*p).sum():7.3f} {p[5:].sum():9.3e} {p[10:].sum():9.3e} {p[20:].sum():9.3e} " + " ".join(f"{x*100:8.3f}" for x in el), flush=True)
        for bs, bm in ((5.0, 3.0),):
            t0 = time.time(); mc = gillespie(lam, sector, bs, bm, T); p = res[(bs, bm)]
            se = np.sqrt(mc * (1 - mc) / 200_000); ok = mc > 0; z = np.abs(p - mc)[ok] / se[ok]
            elm, ele = tranche_el(mc, n), tranche_el(p, n)
            print(f"Monte Carlo check, beta_s={bs}, beta_m={bm}, 2e5 Gillespie paths ({time.time()-t0:.0f} s): max |z| over "
                  f"{ok.sum()} occupied counts {z.max():.2f}; tranche EL MC " + " ".join(f"{x*100:.3f}" for x in elm)
                  + " vs exact " + " ".join(f"{x*100:.3f}" for x in ele), flush=True)

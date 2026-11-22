"""
Corollary-1 locality test: regional fatal shocks on sliding windows of w consecutive countries.

Window W_a = {a, ..., a+w-1}, a = 0..n-w, rate mu each, independent severities, fatal.  Own rate
L_i - mu * #(windows containing i), so each country keeps its base-case shared rate when mu = C_PAIR / w.
At any cut, w-1 windows straddle, so the EXACT (uncompressed) MPS has bond <= (c+1)^(w-1), independent of n.
Conditioning on shock counts costs (c+1)^(n-w+1); Sundt / dense cost (c+1)^n.  The MPS is built without any
truncation; compression afterwards is reported only to show how much slack the bound has.
"""
import numpy as np, math, time, itertools, sys
from scipy.linalg import expm
from tn_mps import MPS, M_of, D, L_K, L_T, lam_K, lam_T, C_PAIR
from latent_poly import _compress
T = 3.0
C = D - 1

def setup(n, w, mu):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    Ms = [M_of(lam_K / L_K if i % 2 == 0 else lam_T / L_T) for i in range(n)]
    cover = np.array([sum(1 for a in range(n - w + 1) if a <= i < a + w) for i in range(n)])
    own = Ls - mu * cover; assert (own > 0).all()
    return own, Ms

def apply_window(psi, a, w, mu, Ms):
    """exact MPO of bond c+1 on sites a..a+w-1: sum_k pi_k (x)_{i in W} M_i^k, M^k = E for k >= c."""
    lam = T * mu
    pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(C)]; pi.append(1 - sum(pi))
    K = len(pi)
    for s in range(a, a + w):
        Wk = np.array([np.linalg.matrix_power(Ms[s], k) for k in range(K)])          # [k, o, i]
        A = psi.A[s]; l, _, r = A.shape
        if s == a:
            B = np.einsum("koi,lir->lokr", Wk * np.array(pi)[:, None, None], A).reshape(l, D, K * r)
        elif s == a + w - 1:
            B = np.einsum("koi,lir->klor", Wk, A).reshape(K * l, D, r)
        else:
            B = np.einsum("koi,lir,kq->klo qr".replace(" ", ""), Wk, A, np.eye(K)).reshape(K * l, D, K * r)
        psi.A[s] = B

def build(n, w=3, mu=None, compress_each=False):
    mu = C_PAIR / w if mu is None else mu
    own, Ms = setup(n, w, mu); psi = MPS(n)
    for i in range(n): psi.apply_local(i, expm(T * own[i] * (Ms[i] - np.eye(D))))
    for a in range(n - w + 1):
        apply_window(psi, a, w, mu, Ms)
        if compress_each: _compress(psi, 1e-15)
    return psi

def exhausted_count(psi):
    n = psi.n; v = np.ones(1)[None, :] * 0; v = np.zeros((1, 1)); v[0, 0] = 1
    for s in range(n):
        A = psi.A[s]; l, d, r = A.shape; S = v.shape[1]; new = np.zeros((r, S + 1))
        new[:, :S] += np.einsum("ls,lxr->rs", v, A[:, :C, :]); new[:, 1:] += np.einsum("ls,lr->rs", v, A[:, C, :])
        v = new
    return v[0]

def dense(n, w=3, mu=None):
    mu = C_PAIR / w if mu is None else mu
    own, Ms = setup(n, w, mu)
    p = np.zeros((D,) * n); p[(0,) * n] = 1
    def apply(site, M):
        nonlocal p
        p = np.moveaxis(np.tensordot(M, p, axes=([1], [site])), 0, site)
    for i in range(n): apply(i, expm(T * own[i] * (Ms[i] - np.eye(D))))
    lam = T * mu
    for a in range(n - w + 1):                                  # independent check: Poisson series to K = 60
        out = np.zeros_like(p); q = p.copy()
        for k in range(60):
            out += math.exp(-lam) * lam ** k / math.factorial(k) * q
            for s in range(a, a + w): q = np.moveaxis(np.tensordot(Ms[s], q, axes=([1], [s])), 0, s)
        p = out
    cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
    return np.array([p[cnt == k].sum() for k in range(n + 1)])

if __name__ == "__main__":
    for n in (4, 6, 7):
        e = exhausted_count(build(n)); d = dense(n)
        print(f"validation n={n}: max |MPS - dense| over exhausted-count distribution = {np.abs(e - d).max():.1e}", flush=True)
    print(f"\nwindow width w=3, mu = C_PAIR/3, exact construction (no truncation)")
    print(f"{'n':>5s} {'exact chi':>9s} {'bound':>6s} {'chi@1e-15':>9s} {'build (s)':>9s} {'P(all exh.)':>12s} {'P(>=half)':>11s} {'P(>=3 exh.)':>12s} {'cond. configs':>14s}", flush=True)
    for n in (10, 30, 100, 300, 1000):
        t0 = time.time(); psi = build(n); chi = psi.max_bond; cnt = exhausted_count(psi); dt = time.time() - t0
        _compress(psi, 1e-15)
        print(f"{n:5d} {chi:9d} {5**2:6d} {psi.max_bond:9d} {dt:9.2f} {cnt[n]:12.3e} {cnt[(n+1)//2:].sum():11.3e} {cnt[3:].sum():12.3e} {'5^%d' % (n-2):>14s}", flush=True)
    print("\nwider windows, n = 100:")
    for w in (2, 3, 4, 5):
        t0 = time.time(); psi = build(100, w=w); chi = psi.max_bond; cnt = exhausted_count(psi); dt = time.time() - t0
        print(f"  w={w}: exact chi={chi} (bound {5**(w-1)}), {dt:.2f} s, P(>=3 exh.)={cnt[3:].sum():.3e}", flush=True)

def cluster_prob(psi, run=3):
    """P(some `run` consecutive units all exhausted): transfer matrix with states 0..run-1 = current run, run = found."""
    v = np.zeros((1, run + 1)); v[0, 0] = 1
    for A in psi.A:
        ex, nx = A[:, C, :], A[:, :C, :].sum(1)
        new = np.zeros((A.shape[2], run + 1))
        for s in range(run):
            new[:, 0] += v[:, s] @ nx
            new[:, s + 1] += v[:, s] @ ex
        new[:, run] += v[:, run] @ (ex + nx)
        v = new
    return v[0, run]

def cluster_table():
    print(f"\nP(3 neighbouring countries all exhausted): window shocks vs same marginals without them", flush=True)
    for n in (10, 30, 100, 300, 1000):
        t0 = time.time(); a = cluster_prob(build(n)); dt = time.time() - t0
        b = cluster_prob(build(n, mu=0.0))
        print(f"  n={n:5d}: with windows {a:.3e}  independent {b:.3e}  ratio {a/b:7.1f}  ({dt:.2f} s)", flush=True)

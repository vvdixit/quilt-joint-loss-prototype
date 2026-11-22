"""
Paper-2 boundary experiment, version 3: PERSISTENT latent factors (regime / parameter uncertainty).

rate_i(z) = Lambda_i * exp(sigma * sum_k g_ik zeta_k - sigma^2/2 * sum_k g_ik^2)   (mean-one, log-linear)
z persistent over the 3-year term  =>  term(.|z) = exp(3 G(z)) |0>  (capped shifts commute),
term = sum_z pi(z) term(.|z): a mixture of Q^m product states (c_pair = 0) or MPS (c_pair > 0).

The exact representation across any cut has rank <= Q^m.  We measure the COMPRESSED bond dimension at
singular-value cutoff tau (the effective rank the exact method must carry), as a function of the number
of global modes m and the loading strength sigma, at n large enough that 5^(n/2) >> Q^m.
Classical conditioning costs Q^m * n;  Monte Carlo ~ 1/(delta^2 a);  QAE ~ 150/(delta sqrt(a)):  neither depends on m.
"""
import numpy as np, itertools, time, math
from scipy.linalg import expm
from tn_mps import MPS, M_of, D, L_K, L_T, lam_K, lam_T, C_PAIR
from latent_modes import gauss_hermite_levels, site_params
from latent_modes2 import apply_sum_of_products

def mixture_chunked(terms_iter, n, tol, chunk=48):
    """Sum of weighted MPS (as (weight, MPS) iterator), accumulated in chunks with compression."""
    acc = None
    buf, wts = [], []
    def flush():
        nonlocal acc, buf, wts
        if not buf: return
        parts = ([acc] if acc is not None else []) + buf; ws = ([1.0] if acc is not None else []) + wts
        out = MPS(n)
        for s in range(n):
            blocks = [m.A[s] for m in parts]
            if s == 0:   B = np.concatenate([w * b for w, b in zip(ws, blocks)], axis=2)
            elif s == n - 1: B = np.concatenate(blocks, axis=0)
            else:
                L = sum(b.shape[0] for b in blocks); R = sum(b.shape[2] for b in blocks)
                B = np.zeros((L, D, R)); l = r = 0
                for b in blocks:
                    B[l:l + b.shape[0], :, r:r + b.shape[2]] = b; l += b.shape[0]; r += b.shape[2]
            out.A[s] = B
        out.compress(tol); acc = out; buf, wts = [], []
    for w, m in terms_iter:
        buf.append(m); wts.append(w)
        if len(buf) >= chunk: flush()
    flush(); return acc

def persistent_latent_term(n, m, Q, sigma, years=3, c_pair=0.0, tol=1e-13):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]
    zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    def terms():
        for zi in itertools.product(range(Q), repeat=m):
            z = zl[list(zi)]; w = float(np.prod(zw[list(zi)]))
            mult = np.exp(sigma * G @ z - 0.5 * sigma**2 * (G**2).sum(1))
            psi = MPS(n)
            for i in range(n):
                psi.apply_local(i, expm(years * (Ls[i] * mult[i] - (n - 1) * c_pair) * (Ms[i] - np.eye(D))))
            if c_pair > 0:
                for i, j in itertools.combinations(range(n), 2):
                    psi.apply_pair(i, j, expm(years * c_pair * (np.kron(Ms[i], Ms[j]) - np.eye(D * D)))); psi.compress(tol)
            yield w, psi
    t0 = time.time(); term = mixture_chunked(terms(), n, tol); t = time.time() - t0
    # targets: >= half exhausted, all exhausted, L > n*40m
    ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in term.A]
    v = np.zeros((1, 1)); v[0, 0] = 1
    for s in range(n):
        A = ind[s]; l, d, r = A.shape; S = v.shape[1]; new = np.zeros((r, S + 1))
        for x in range(2): new[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    ge_half = v[0, int(np.ceil(n / 2)):].sum(); allx = v[0, n]
    sdist = term.sum_distribution(); L_over = sdist[np.arange(len(sdist)) * 70 / 4 > n * 40].sum()
    return dict(chi=term.max_bond, time=t, ge_half=ge_half, all_exh=allx, L_over=L_over, Qm=Q**m)

def dense_check(n, m, Q, sigma, years=3):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    tot = np.zeros([D] * n)
    for zi in itertools.product(range(Q), repeat=m):
        z = zl[list(zi)]; w = np.prod(zw[list(zi)]); mult = np.exp(sigma * G @ z - 0.5 * sigma**2 * (G**2).sum(1))
        p = np.array([1.0])
        for i in range(n): p = np.kron(p, expm(years * Ls[i] * mult[i] * (Ms[i] - np.eye(D)))[:, 0])
        tot += w * p.reshape([D] * n)
    ex = (np.arange(D) == 4).astype(float); cnt = np.zeros(n + 1)
    for idx in itertools.product(range(D), repeat=n): cnt[sum(1 for a in idx if a == 4)] += tot[idx]
    return cnt[int(np.ceil(n / 2)):].sum()

if __name__ == "__main__":
    print("validation vs dense conditioning (n=5, Q=3), target P(>= half exhausted):")
    for m, sigma in ((1, 0.5), (2, 1.0), (3, 1.0)):
        r = persistent_latent_term(5, m, 3, sigma); ex = dense_check(5, m, 3, sigma)
        print(f"  m={m} sigma={sigma}: MPS {r['ge_half']:.6e}  dense {ex:.6e}  rel.diff {abs(r['ge_half']-ex)/ex:.1e}  chi={r['chi']}")
    n, Q = 16, 4
    print(f"\nn={n}, Q={Q} levels, persistent global modes, cutoff 1e-13. chi = compressed bond dimension of the exact term state.")
    print(f"{'sigma':>6s} {'m':>2s} {'Q^m':>5s} {'chi':>4s} {'time':>8s} {'P(>=half exh.)':>15s} {'P(all exh.)':>12s} {'QAE q@10%':>10s} {'MC@10%':>9s}")
    for sigma in (0.3, 0.6, 1.0, 1.5):
        for m in (0, 1, 2, 3, 4, 5, 6):
            r = persistent_latent_term(n, m, Q, sigma); a = r['ge_half']
            print(f"{sigma:6.1f} {m:2d} {r['Qm']:5d} {r['chi']:4d} {r['time']:7.1f}s {a:15.3e} {r['all_exh']:12.3e} {150/(0.1*np.sqrt(a)):10.1e} {1/(0.01*a):9.1e}", flush=True)
        print()

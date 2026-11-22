"""
Paper 2, matched persistence test.  Same model, same sigma, n, Q, loadings; only the persistence differs.

rate_i(z) = own_i * exp(sigma g_i.z - sigma^2 |g_i|^2 / 2),  g_ik = cos(pi (k+1) x_i),  z ~ Q-point Gauss-Hermite^m.
  persistent : z drawn once for the 3-year term     p = sum_z pi(z) (x)_i exp(3 r_i(z) (M_i - I)) e0
  re-drawn   : z drawn afresh each year             p = Abar^3 e0,  Abar = sum_z pi(z) (x)_i exp(r_i(z) (M_i - I))
Both have the same one-year distribution.  Optional split pairwise shared events (rate C_PAIR/(n-1)) commute
with everything and are applied to both.  Dense tensors (n <= 10); we report the numerical rank at every cut
(singular values > tau * largest), i.e. the bond dimension an exact MPS must carry.
"""
import numpy as np, itertools, time, sys
from scipy.linalg import expm
from tn_mps import M_of, D, L_K, L_T, lam_K, lam_T, C_PAIR
from latent_modes import gauss_hermite_levels

def setup(n, m, Q, sigma, pairs):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    Ms = [M_of(lam_K / L_K if i % 2 == 0 else lam_T / L_T) for i in range(n)]
    own = Ls - C_PAIR if pairs else Ls
    xs = (np.arange(n) + 0.5) / n
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs]).reshape(n, m)
    zl, zw = gauss_hermite_levels(Q)
    Z = np.array(list(itertools.product(zl, repeat=m)), dtype=float).reshape(Q ** m, m)
    W = np.array([np.prod(c) for c in itertools.product(zw, repeat=m)], dtype=float)
    mult = np.exp(sigma * Z @ G.T - 0.5 * sigma ** 2 * (G ** 2).sum(1))      # [z, i]
    return own, Ms, mult, W

def site_ops(own, Ms, mult, years):
    """B[i][z] = exp(years * r_i(z) (M_i - I)), via eigen-free closed form: M is upper-triangular nilpotent+I-free."""
    n = len(Ms); out = []
    for i in range(n):
        A = Ms[i] - np.eye(D)
        out.append(np.array([expm(years * own[i] * mz * A) for mz in mult[:, i]]))   # [z, 5, 5]
    return out

def apply_mixture(p, B, W, batch=32):
    """sum_z W_z (x)_i B[i][z] applied to dense tensor p."""
    n = p.ndim; out = np.zeros_like(p)
    for s in range(0, len(W), batch):
        X = np.broadcast_to(p, (min(batch, len(W) - s),) + p.shape).copy()
        for i in range(n):
            Bi = B[i][s:s + batch]                                                # [b, o, a]
            X = np.moveaxis(np.einsum("boa,ba...->bo...", Bi, np.moveaxis(X, i + 1, 1)), 1, i + 1)
        out += np.tensordot(W[s:s + batch], X, axes=(0, 0))
    return out

def apply_pairs(p, Ms, n, years=3):
    cp = C_PAIR / (n - 1)
    for i, j in itertools.combinations(range(n), 2):
        P = expm(years * cp * (np.kron(Ms[i], Ms[j]) - np.eye(D * D))).reshape(D, D, D, D)
        p = np.moveaxis(np.tensordot(P, p, axes=([2, 3], [i, j])), [0, 1], [i, j])
    return p

def cut_ranks(p, taus=(1e-13, 1e-10)):
    n = p.ndim; res = {t: [] for t in taus}
    for j in range(1, n):
        sv = np.linalg.svd(p.reshape(D ** j, -1), compute_uv=False)
        for t in taus: res[t].append(int((sv > t * sv[0]).sum()))
    return {t: max(v) for t, v in res.items()}

def run(n, m, Q, sigma, pairs):
    own, Ms, mult, W = setup(n, m, Q, sigma, pairs)
    e0 = np.zeros((D,) * n); e0[(0,) * n] = 1
    t0 = time.time()
    pers = apply_mixture(e0, site_ops(own, Ms, mult, 3), W)
    B1 = site_ops(own, Ms, mult, 1); red = e0
    for _ in range(3): red = apply_mixture(red, B1, W)
    if pairs: pers, red = apply_pairs(pers, Ms, n), apply_pairs(red, Ms, n)
    rp, rr = cut_ranks(pers), cut_ranks(red)
    allp, allr = pers[(D - 1,) * n], red[(D - 1,) * n]
    return rp, rr, allp, allr, time.time() - t0

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ms = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 3, 4, 5]
    pairs = len(sys.argv) > 3 and sys.argv[3] == "pairs"
    Q = 4
    print(f"n={n}, Q={Q}, {'split pairwise events + ' if pairs else ''}log-linear latent modes on own rates; "
          f"rank = max over cuts of #sv > tau*sv_max", flush=True)
    print(f"{'sigma':>5s} {'m':>2s} {'Q^m':>5s} {'pers@1e-13':>10s} {'redraw@1e-13':>12s} {'pers@1e-10':>10s} {'redraw@1e-10':>12s} "
          f"{'P(all) pers':>12s} {'P(all) redraw':>13s} {'time':>7s}", flush=True)
    for sigma in (0.3, 0.6, 1.0):
        for m in ms:
            rp, rr, ap, ar, dt = run(n, m, Q, sigma, pairs)
            print(f"{sigma:5.1f} {m:2d} {Q**m:5d} {rp[1e-13]:10d} {rr[1e-13]:12d} {rp[1e-10]:10d} {rr[1e-10]:12d} "
                  f"{ap:12.3e} {ar:13.3e} {dt:6.1f}s", flush=True)

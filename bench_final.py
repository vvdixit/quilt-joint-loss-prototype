"""
Paper 1, Table 4: exact actuarial methods vs MPS, same model, single thread.
Run as:  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 bench_final.py

Model as exact_baselines.py (split pairwise earthquake events, cap 4, 3-year term).
  ref      truncation-free dense product of the commuting factors (Theorem 1 on the full lattice), n <= 10
  sundt    multivariate Panjer recursion over all 2^n marginals + inclusion-exclusion for the caps
  generic  sparse generator exp(3G) e0 by expm_multiply (no structure used), n <= 7
  mps      exp(3G) as a product of gates (Proposition 1), cutoff 1e-15
"""
import numpy as np, itertools, time, sys
from scipy.linalg import expm
from tn_mps import MPS, M_of, D
from exact_baselines import params, sundt_capped, dense_capped, targets_from_dense

def dense_product(n, T=3.0):
    own, ws, cp = params(n); Ms = [M_of(w) for w in ws]
    p = np.zeros((D,) * n); p[(0,) * n] = 1
    for i in range(n): p = np.moveaxis(np.tensordot(expm(T * own[i] * (Ms[i] - np.eye(D))), p, axes=([1], [i])), 0, i)
    for i, j in itertools.combinations(range(n), 2):
        P = expm(T * cp * (np.kron(Ms[i], Ms[j]) - np.eye(D * D))).reshape(D, D, D, D)
        p = np.moveaxis(np.tensordot(P, p, axes=([2, 3], [i, j])), [0, 1], [i, j])
    return p

def mps_direct(n, T=3.0, tol=1e-15):
    own, ws, cp = params(n); Ms = [M_of(w) for w in ws]; psi = MPS(n)
    for i in range(n): psi.apply_local(i, expm(T * own[i] * (Ms[i] - np.eye(D))))
    for i, j in itertools.combinations(range(n), 2):
        psi.apply_pair(i, j, expm(T * cp * (np.kron(Ms[i], Ms[j]) - np.eye(D * D)))); psi.compress(tol)
    return psi

def exhausted_count(psi):
    v = np.zeros((1, 1)); v[0, 0] = 1
    for A in psi.A:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + 1))
        new[:, :S] += np.einsum("ls,lxr->rs", v, A[:, :D - 1, :]); new[:, 1:] += np.einsum("ls,lr->rs", v, A[:, D - 1, :])
        v = new
    return v[0]

if __name__ == "__main__":
    nmax_sundt = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    print(f"{'n':>3s} {'states':>10s} {'ref P(all)':>12s} {'sundt s':>9s} {'sundt rel.err':>13s} {'generic s':>9s} "
          f"{'mps s':>7s} {'chi':>4s} {'mps rel.err':>11s} {'P(>=3 exh.)':>12s}", flush=True)
    for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 30, 40):
        ref = None
        if n <= 10: ref = dense_product(n)[(D - 1,) * n]
        ss = se = gs = ""
        if n <= nmax_sundt:
            t0 = time.time(); g = sundt_capped(n); ss = f"{time.time() - t0:9.3f}"
            se = f"{(g[(D - 1,) * n] - ref) / ref:13.1e}"
        if n <= 7:
            t0 = time.time(); dense_capped(n); gs = f"{time.time() - t0:9.3f}"
        t0 = time.time(); psi = mps_direct(n); cnt = exhausted_count(psi); ms = time.time() - t0
        me = f"{(cnt[n] - ref) / ref:11.1e}" if ref else ""
        refs = f"{ref:12.4e}" if ref else ""
        print(f"{n:3d} {D**n:10.2e} {refs:>12s} {ss:>9s} {se:>13s} {gs:>9s} {ms:7.3f} {psi.max_bond:4d} {me:>11s} {cnt[3:].sum():12.4e}", flush=True)

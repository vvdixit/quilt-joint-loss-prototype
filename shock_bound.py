"""Theorem check: a fatal common shock with independent per-unit severities on a capped lattice of size c+1 is an
exact MPO of bond dimension <= c+1, whatever the number of units it hits; m shock types give bond <= (c+1)^m."""
import numpy as np, itertools, time, math
from scipy.linalg import expm
from tn_mps import MPS, M_of, D, L_K, L_T, lam_K, lam_T
from latent_modes2 import apply_sum_of_products
from latent_poly import _compress
T = 3.0
def setup(n):
    Ls = [L_K if i % 2 == 0 else L_T for i in range(n)]; Ms = [M_of(lam_K / L_K if i % 2 == 0 else lam_T / L_T) for i in range(n)]
    return Ls, Ms
def shock_terms(n, S, lam, Ms, p=1.0, K=60):
    """terms of exp(T*lam*(O - I)), O = (x)_{i in S} A_i, A_i = (1-p) I + p M_i. Fatal (p=1): exact 5 terms."""
    E = np.zeros((D, D)); E[D - 1, :] = 1
    if p == 1.0:
        w = [math.exp(-T * lam) * (T * lam) ** k / math.factorial(k) for k in range(D - 1)]; w.append(1 - sum(w))
        ops = [[(np.linalg.matrix_power(Ms[i], k) if k < D - 1 else E) if i in S else np.eye(D) for i in range(n)] for k in range(D)]
        assert all(np.allclose(np.linalg.matrix_power(Ms[i], D - 1), E) for i in range(n))
        return w, ops
    A = [(1 - p) * np.eye(D) + p * Ms[i] for i in range(n)]
    w = [math.exp(-T * lam) * (T * lam) ** k / math.factorial(k) for k in range(K)]
    ops = [[np.linalg.matrix_power(A[i], k) if i in S else np.eye(D) for i in range(n)] for k in range(K)]
    return w, ops
def build(n, shocks, tol=None, p=1.0):
    Ls, Ms = setup(n); psi = MPS(n)
    for i in range(n): psi.apply_local(i, expm(T * Ls[i] * (Ms[i] - np.eye(D))))
    for S, lam in shocks:
        w, ops = shock_terms(n, S, lam, Ms, p)
        if tol is None:      # exact, no compression: apply as MPO
            Qn = len(w); new = []
            for i in range(n):
                A = psi.A[i]; l, _, r = A.shape; W = np.array([ops[q][i] for q in range(Qn)])
                if i == 0:   B = np.einsum("qoi,lis->loqs", W * np.array(w)[:, None, None], A).reshape(l, D, Qn * r)
                elif i == n - 1: B = np.einsum("qoi,lis->qlos", W, A).reshape(Qn * l, D, r)
                else:        B = np.einsum("qoi,lis,qp->qlops", W, A, np.eye(Qn)).reshape(Qn * l, D, Qn * r)
                new.append(B)
            psi.A = new
        else:
            apply_sum_of_products(psi, w, ops, tol)
    return psi
def count_exhausted(psi):
    n = psi.n; ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in psi.A]
    v = np.zeros((1, 1)); v[0, 0] = 1
    for s in range(n):
        A = ind[s]; l, d, r = A.shape; Sz = v.shape[1]; new = np.zeros((r, Sz + 1))
        for x in range(2): new[:, x:x + Sz] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    return v[0]
def dense(n, shocks):
    Ls, Ms = setup(n); G = np.zeros((D ** n, D ** n)); I = np.eye(D)
    def kron_list(L):
        out = np.array([[1.0]])
        for X in L: out = np.kron(out, X)
        return out
    for i in range(n): G += Ls[i] * (kron_list([Ms[j] if j == i else I for j in range(n)]) - np.eye(D ** n))
    for S, lam in shocks: G += lam * (kron_list([Ms[j] if j in S else I for j in range(n)]) - np.eye(D ** n))
    p = expm(T * G)[:, 0].reshape([D] * n); cnt = np.zeros(n + 1)
    for idx in itertools.product(range(D), repeat=n): cnt[sum(1 for a in idx if a == 4)] += p[idx]
    return cnt
if __name__ == "__main__":
    c = 0.003
    n = 5; shocks = [(set(range(n)), 2 * c), (set(range(0, n, 2)), c)]
    e = count_exhausted(build(n, shocks)); d = dense(n, shocks)
    print(f"n=5, 2 fatal shock types: exact-MPO vs dense max |diff| over exhausted-count distribution = {np.abs(e - d).max():.1e}")
    print(f"\n{'n':>3s} {'m':>2s} {'bound (c+1)^m':>14s} {'exact chi (no compression)':>27s} {'compressed chi (1e-15)':>23s} {'time':>7s} {'P(all exh.)':>12s} {'P(>=n/2 exh.)':>14s}")
    for n in (10, 30, 60):
        fam = [(set(range(n)), 2 * c), (set(range(n // 2)), c), (set(range(n // 2, n)), c), (set(range(0, n, 3)), c)]
        for m in (1, 2, 3, 4):
            t0 = time.time(); psi = build(n, fam[:m]); chi_ex = psi.max_bond; _compress(psi, 1e-15); dt = time.time() - t0
            cnt = count_exhausted(psi)
            print(f"{n:3d} {m:2d} {5**m:14d} {chi_ex:27d} {psi.max_bond:23d} {dt:6.2f}s {cnt[n]:12.3e} {cnt[(n+1)//2:].sum():14.3e}", flush=True)
    print("\nnot-necessarily-fatal single all-unit shock (each unit hit with prob p), compressed at 1e-13:")
    for n in (10, 30):
        for p in (1.0, 0.9, 0.5, 0.2):
            psi = build(n, [(set(range(n)), 2 * c)], tol=1e-13, p=p); print(f"  n={n:3d} p={p}: chi={psi.max_bond}")

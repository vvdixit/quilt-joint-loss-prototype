"""latent_mb with (a) Fourier-extension nodes (imaginary exponents, LS weights) as an alternative to the Mellin-Barnes
contour and (b) logging of the intermediate bond dimension while the auxiliary index is still carried."""
import numpy as np, math, time
from scipy.special import loggamma
from tn_mps import M_of, D, MPS
from latent_modes import gauss_hermite_levels, site_params
from latent_poly import _compress

def nodes_mb(c=0.5, h=0.25, N=80):
    t = np.arange(-N, N + 1) * h; s = c + 1j * t
    return s, [(h / (2 * np.pi)) * np.exp(loggamma(s + p)) for p in range(4)]

def nodes_fourier(J=80, P=45.0, umin=-18.0, umax=12.5):
    t = 2 * np.pi * np.arange(-J, J + 1) / P; s = 1j * t
    u = np.linspace(umin, umax, 8000); g = np.array([np.exp(-np.exp(u)) * np.exp(p * u) for p in range(4)]).T
    A = np.exp(-1j * np.outer(u, t)); U, sv, Vh = np.linalg.svd(A, full_matrices=False); keep = sv > 1e-13 * sv[0]
    w = Vh[keep].conj().T @ ((U[:, keep].conj().T @ g) / sv[keep, None])        # (J, 4): kernel_p(u) ~ sum_j w[j,p] e^{-s_j u}
    return s, [w[:, p] for p in range(4)]

def build(n, m, Q, sigma, s, W, tol=1e-12, years=3):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (kk + 1) * x) for kk in range(m)] for x in xs])
    t0 = time.time(); Jn = len(s); J = Jn + 1; e0, e4 = np.eye(D)[0], np.eye(D)[4]
    psi = MPS(n); psi.A = []
    for i in range(n):
        rho = years * Ls[i] * np.exp(-0.5 * sigma**2 * (G[i] ** 2).sum())
        a = np.zeros((J, D), dtype=complex)
        for p in range(4):
            a[:Jn] += np.outer(W[p] / math.factorial(p) * rho ** (-s), np.linalg.matrix_power(Ms[i], p) @ e0 - e4)
        a[Jn] = e4
        psi.A.append(a.T.reshape(1, D * J, 1).astype(complex))
    expo = np.concatenate([-s, [0.0]]); Dloc = D * J; chi_int = []
    for kk in range(m):
        new = []
        for i in range(n):
            A = psi.A[i]; l, _, r = A.shape
            diag = np.exp(np.outer(zl, expo * sigma * G[i, kk]))
            Wq = np.array([np.kron(np.eye(D), np.diag(diag[q])) for q in range(Q)])
            if i == 0:   Bt = np.einsum("qoi,lis->loqs", Wq * zw[:, None, None], A).reshape(l, Dloc, Q * r)
            elif i == n - 1: Bt = np.einsum("qoi,lis->qlos", Wq, A).reshape(Q * l, Dloc, r)
            else:        Bt = np.einsum("qoi,lis,qp->qlops", Wq, A, np.eye(Q)).reshape(Q * l, Dloc, Q * r)
            new.append(Bt)
        psi.A = new; _compress(psi, tol); chi_int.append(psi.max_bond)
    psi.A = [A.reshape(A.shape[0], D, J, A.shape[2]).sum(2) for A in psi.A]; _compress(psi, tol)
    ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in psi.A]
    v = np.zeros((1, 1), dtype=complex); v[0, 0] = 1
    for st in range(n):
        A = ind[st]; l, d, r = A.shape; S = v.shape[1]; nw = np.zeros((r, S + 1), dtype=complex)
        for x in range(2): nw[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = nw
    cnt = np.real(v[0])
    return dict(J=J, chi_int=chi_int, chi=psi.max_bond, time=time.time() - t0, ge_half=cnt[int(np.ceil(n / 2)):].sum())

if __name__ == "__main__":
    n, Q, sigma = 8, 4, 1.0
    ref = {2: 6.2089e-05, 3: 3.9834e-05, 4: 2.3787e-05}
    print(f"n={n}: intermediate bond dimension (per mode, aux index carried) and timing; Fourier vs Mellin-Barnes nodes")
    print(f"{'m':>2s} {'nodes':>14s} {'J':>4s} {'chi_int per mode':>24s} {'chi':>4s} {'time':>7s} {'rel.diff':>9s}")
    for m in (2, 3, 4):
        for name, (s, W) in (("MB h=.25 N=80", nodes_mb(0.5, 0.25, 80)), ("Fourier J=60", nodes_fourier(60)), ("Fourier J=80", nodes_fourier(80))):
            r = build(n, m, Q, sigma, s, W)
            print(f"{m:2d} {name:>14s} {r['J']:4d} {str(r['chi_int']):>24s} {r['chi']:4d} {r['time']:6.1f}s {abs(r['ge_half']-ref[m])/ref[m]:9.1e}", flush=True)

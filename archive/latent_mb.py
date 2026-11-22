"""
Polynomial-in-m construction of the persistent log-linear latent model via the Poisson closed form and a
Mellin-Barnes exponential sum.

Conditional term vector (capped chain, M^4 e0 = e4):  v_i(r) = e4 + sum_{p<4} e^{-r} r^p / p! (M_i^p e0 - e4),
r = rho_i e^{u},  u = sigma sum_k g_ik zeta_k.   Mellin-Barnes:  e^{-r} r^p = (1/2 pi i) int Gamma(s+p) r^{-s} ds,
trapezoid on Re s = c with nodes s_j = c + i j h:  e^{-r} r^p ~ sum_j W_j^{(p)} r^{-s_j}.
Each r^{-s_j} = rho^{-s_j} prod_k exp(-s_j sigma g_ik zeta_k) factorises over modes, so with an auxiliary index j
per site the field enters through m MPOs of bond dimension Q (diagonal in j).  Cost poly(m); error set by (h, N).
"""
import numpy as np, math, time
from scipy.special import loggamma
from tn_mps import M_of, D
from latent_modes import gauss_hermite_levels, site_params
from latent_poly import _compress
from tn_mps import MPS

def mb_weights(c, h, N):
    t = np.arange(-N, N + 1) * h; s = c + 1j * t
    W = [(h / (2 * np.pi)) * np.exp(loggamma(s + p)) for p in range(4)]
    return s, W

def latent_term_mb(n, m, Q, sigma, c=0.5, h=0.25, N=80, tol=1e-12, years=3, k_target=None):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (kk + 1) * x) for kk in range(m)] for x in xs])
    t0 = time.time()
    s, W = mb_weights(c, h, N); Jn = len(s); J = Jn + 1                      # last aux index = constant e4 term
    e0, e4 = np.eye(D)[0], np.eye(D)[4]
    psi = MPS(n); psi.A = []
    for i in range(n):
        rho = years * Ls[i] * np.exp(-0.5 * sigma**2 * (G[i] ** 2).sum())
        a = np.zeros((J, D), dtype=complex)
        for p in range(4):
            vec = np.linalg.matrix_power(Ms[i], p) @ e0 - e4
            a[:Jn] += np.outer(W[p] / math.factorial(p) * rho ** (-s), vec)
        a[Jn] = e4
        psi.A.append(a.T.reshape(1, D * J, 1).astype(complex))            # combined index x*J + j
    expo = np.concatenate([-s, [0.0]])                                      # exponent per aux index
    Dloc = D * J
    for kk in range(m):
        new = []
        for i in range(n):
            A = psi.A[i]; l, _, r = A.shape
            diag = np.exp(np.outer(zl, expo * sigma * G[i, kk]))             # (Q, J)
            Wq = np.array([np.kron(np.eye(D), np.diag(diag[q])) for q in range(Q)])
            if i == 0:   Bt = np.einsum("qoi,lis->loqs", Wq * zw[:, None, None], A).reshape(l, Dloc, Q * r)
            elif i == n - 1: Bt = np.einsum("qoi,lis->qlos", Wq, A).reshape(Q * l, Dloc, r)
            else:        Bt = np.einsum("qoi,lis,qp->qlops", Wq, A, np.eye(Q)).reshape(Q * l, Dloc, Q * r)
            new.append(Bt)
        psi.A = new; _compress(psi, tol)
    psi.A = [A.reshape(A.shape[0], D, J, A.shape[2]).sum(2) for A in psi.A]; _compress(psi, tol)
    chi = psi.max_bond
    ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in psi.A]
    v = np.zeros((1, 1), dtype=complex); v[0, 0] = 1
    for st in range(n):
        A = ind[st]; l, d, r = A.shape; S = v.shape[1]; nw = np.zeros((r, S + 1), dtype=complex)
        for x in range(2): nw[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = nw
    cnt = np.real(v[0])
    return dict(chi=chi, time=time.time() - t0, J=J, ge_half=cnt[int(np.ceil(n / 2)):].sum(), ge2=cnt[2:].sum(), mass=cnt.sum())

if __name__ == "__main__":
    from latent_modes3 import persistent_latent_term
    n, Q, sigma = 8, 4, 1.0
    print(f"n={n}, Q={Q}, sigma={sigma}. Mellin-Barnes construction (aux nodes J) vs brute-force mixture (Q^m terms)")
    print(f"{'m':>2s} {'Q^m':>6s} {'brute chi':>9s} {'brute time':>10s} {'P(>=4) brute':>13s} {'J':>4s} {'MB chi':>6s} {'MB time':>8s} {'P(>=4) MB':>12s} {'rel.diff':>9s} {'mass-1':>8s}")
    for m in (2, 3, 4, 5, 6, 7):
        b = persistent_latent_term(n, m, Q, sigma)
        for (h, N) in ((0.25, 80), (0.15, 160)):
            r = latent_term_mb(n, m, Q, sigma, h=h, N=N)
            print(f"{m:2d} {Q**m:6d} {b['chi']:9d} {b['time']:9.1f}s {b['ge_half']:13.4e} {r['J']:4d} {r['chi']:6d} {r['time']:7.1f}s {r['ge_half']:12.4e} {abs(r['ge_half']-b['ge_half'])/b['ge_half']:9.1e} {r['mass']-1:8.1e}", flush=True)

"""
Polynomial-cost construction for the PERSISTENT log-linear latent model.

Site i's conditional term vector depends on the field only through u_i = sigma * sum_k g_ik zeta_k :
    v_i(u) = exp(3 Lambda_i e^{u - c_i} (M_i - I)) e0,   c_i = sigma^2/2 sum_k g_ik^2  (mean-one correction)
Fit v_i(u) ~ sum_j a_ij exp(beta_j u) (exponential sum, shared beta grid) on the range of u the latent grid
reaches.  Then
    sum_z pi(z) (x)_i v_i(u_i(z)) = sum_{j_1..j_n} (x)_i a_{i j_i} * prod_k [ sum_q pi_q prod_i exp(beta_{j_i} sigma g_ik zeta_q) ]
which is: a product state over (site, aux index j), followed by m MPOs of bond dimension Q (one per mode,
each a sum of Q product operators diagonal in j), then a contraction of the aux index.  Cost poly(m).
"""
import numpy as np, time, itertools
from scipy.linalg import expm
from tn_mps import MPS, M_of, D, C_PAIR
from latent_modes import gauss_hermite_levels, site_params

def fit_exp_sums(n, sigma, m, G, zl, Ls, Ms, J=41, B=1.0, npts=3001, years=3):
    """Per site: a_i (J x 5) such that v_i(u) ~ sum_j a_ij exp(beta_j u). Returns betas, coeffs, max fit error."""
    betas = np.linspace(-B, B, J)
    ci = 0.5 * sigma**2 * (G**2).sum(1)
    umax = sigma * (np.abs(G) @ (np.abs(zl).max() * np.ones(m))) if m > 0 else np.zeros(n)
    coeffs, err = [], 0.0
    for i in range(n):
        lo, hi = -umax[i] - 1.0, umax[i] + 1.0
        u = np.linspace(lo, hi, npts)
        V = np.array([expm(years * Ls[i] * np.exp(uu - ci[i]) * (Ms[i] - np.eye(D)))[:, 0] for uu in u])   # (npts, 5)
        A = np.exp(np.outer(u, betas))                                                                       # (npts, J)
        scale = np.abs(A).max(0); A = A / scale
        a, *_ = np.linalg.lstsq(A, V, rcond=None)
        a = a / scale[:, None]
        err = max(err, np.abs(A * scale @ a - V).max())
        coeffs.append(a)
    return betas, coeffs, err

def latent_term_poly(n, m, Q, sigma, J=41, B=1.0, tol=1e-13, years=3):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    t0 = time.time()
    betas, coeffs, fit_err = fit_exp_sums(n, sigma, m, G, zl, Ls, Ms, J=J, B=B, years=years)
    # product state over combined index (x, j): tensor (1, 5*J, 1) per site
    psi = MPS(n)
    psi.A = [coeffs[i].T.reshape(1, D * J, 1) for i in range(n)]            # index = x*J + j
    Dloc = D * J
    for k in range(m):                                                       # per-mode MPO, bond Q, diagonal in j
        new = []
        for i in range(n):
            A = psi.A[i]; l, _, r = A.shape
            diag = np.exp(np.outer(zl, betas * sigma * G[i, k]))             # (Q, J): factor for level q, aux j
            W = np.array([np.kron(np.eye(D), np.diag(diag[q])) for q in range(Q)])    # (Q, Dloc, Dloc)
            if i == 0:   Bt = np.einsum("qoi,lis->loqs", W * zw[:, None, None], A).reshape(l, Dloc, Q * r)
            elif i == n - 1: Bt = np.einsum("qoi,lis->qlos", W, A).reshape(Q * l, Dloc, r)
            else:        Bt = np.einsum("qoi,lis,qp->qlops", W, A, np.eye(Q)).reshape(Q * l, Dloc, Q * r)
            new.append(Bt)
        psi.A = new
        _compress(psi, tol)
    # contract out the aux index: sum over j
    psi.A = [A.reshape(A.shape[0], D, J, A.shape[2]).sum(2) for A in psi.A]
    _compress(psi, tol)
    chi = psi.max_bond
    # targets
    ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in psi.A]
    v = np.zeros((1, 1)); v[0, 0] = 1
    for s in range(n):
        A = ind[s]; l, d, r = A.shape; S = v.shape[1]; new = np.zeros((r, S + 1))
        for x in range(2): new[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    return dict(chi=chi, time=time.time() - t0, fit_err=fit_err, ge_half=v[0, int(np.ceil(n / 2)):].sum(), ge4=v[0, 4:].sum(), total=v[0].sum())

def _compress(psi, tol):
    """compress for arbitrary physical dimension (MPS.compress assumes D; reimplement generically)."""
    n = psi.n
    for s in range(n - 1):
        l, d, r = psi.A[s].shape
        Qm, R = np.linalg.qr(psi.A[s].reshape(l * d, r)); psi.A[s] = Qm.reshape(l, d, -1)
        psi.A[s + 1] = np.einsum("ab,bxr->axr", R, psi.A[s + 1])
    for s in range(n - 1, 0, -1):
        l, d, r = psi.A[s].shape
        U, sv, Vt = np.linalg.svd(psi.A[s].reshape(l, d * r), full_matrices=False)
        keep = sv > tol * sv[0]; keep[0] = True
        U, sv, Vt = U[:, keep], sv[keep], Vt[keep]
        psi.A[s] = Vt.reshape(-1, d, r); psi.A[s - 1] = np.einsum("lxa,ab->lxb", psi.A[s - 1], U * sv)

if __name__ == "__main__":
    n, Q, sigma = 16, 4, 1.0
    ref = {4: 4.940e-09, 5: 1.812e-09, 6: 6.139e-10}      # brute-force mixture, P(>= 8 of 16 exhausted), from latent_modes3 / run_heavy
    print(f"n={n}, Q={Q}, sigma={sigma}: exponential-sum construction (poly in m) vs brute-force mixture (Q^m terms)")
    print(f"{'m':>2s} {'J':>3s} {'fit err':>8s} {'chi':>5s} {'time':>7s} {'P(>=half) poly':>15s} {'brute force':>12s} {'rel.diff':>9s} {'mass':>10s}")
    for m in (4, 5, 6, 7, 8):
        for J in (41, 81):
            r = latent_term_poly(n, m, Q, sigma, J=J)
            rd = f"{abs(r['ge_half'] - ref[m]) / ref[m]:9.1e}" if m in ref else "   (none)"
            print(f"{m:2d} {J:3d} {r['fit_err']:8.1e} {r['chi']:5d} {r['time']:6.1f}s {r['ge_half']:15.4e} {ref.get(m, float('nan')):12.3e} {rd} {r['total']:10.6f}", flush=True)

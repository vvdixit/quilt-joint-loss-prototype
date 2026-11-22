"""
Paper-2 boundary experiment: latent-field dependence.

Model: n countries on a line, x_i in [0,1].  A latent field with m global modes
Z = (Z_1..Z_m), each Z_k taking Q discrete levels with weights pi (Gauss-Hermite style),
drives every country's earthquake rate through a log-linear multiplier
    rate_i(z) = Lambda_i * exp( sigma * sum_k g_ik * zeta(z_k) ),  g_ik = cos(pi k x_i)
Conditional on z, countries are independent compound-Poisson chains (plus, optionally,
the pairwise shared events of the base model, which stay commuting).  The annual joint
distribution is the mixture  p = sum_z pi(z) p(.|z).

Exact methods (MPS or classical conditioning on z) cost ~ Q^m; sampling and QAE do not.
We measure the MPS bond dimension after compression (effective rank), the time, and the
tail target, and put QAE / Monte Carlo query counts on the same axis.
"""
import numpy as np, itertools, time
from scipy.linalg import expm
from tn_mps import MPS, M_of, capped_convolve, D, L_K, L_T, lam_K, lam_T, C_PAIR

def gauss_hermite_levels(Q):
    x, w = np.polynomial.hermite_e.hermegauss(Q)       # probabilists' Hermite: weights for N(0,1)
    return x, w / w.sum()

def site_params(n):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]
    xs = (np.arange(n) + 0.5) / n
    return Ls, ws, xs

def annual_mps_given_z(n, mult, c_pair, Ms, tol):
    """Product of local gates (rates scaled by mult[i]) and pairwise gates; exact (commuting)."""
    Ls, ws, _ = site_params(n)
    psi = MPS(n)
    for i in range(n):
        own = Ls[i] * mult[i] - (n - 1) * c_pair
        psi.apply_local(i, expm(own * (Ms[i] - np.eye(D))))
    if c_pair > 0:
        for i, j in itertools.combinations(range(n), 2):
            psi.apply_pair(i, j, expm(c_pair * (np.kron(Ms[i], Ms[j]) - np.eye(D * D)))); psi.compress(tol)
    return psi

def mps_sum(mps_list, weights, tol):
    """Weighted direct-sum of MPS, then compress."""
    n = mps_list[0].n; out = MPS(n)
    for s in range(n):
        blocks = [m.A[s] for m in mps_list]
        if s == 0:
            B = np.concatenate([w * b for w, b in zip(weights, blocks)], axis=2)
        elif s == n - 1:
            B = np.concatenate(blocks, axis=0)
        else:
            L = sum(b.shape[0] for b in blocks); R = sum(b.shape[2] for b in blocks)
            B = np.zeros((L, D, R)); l = r = 0
            for b in blocks:
                B[l:l + b.shape[0], :, r:r + b.shape[2]] = b; l += b.shape[0]; r += b.shape[2]
        out.A[s] = B
    out.compress(tol); return out

def latent_model(n, m, Q, sigma, c_pair=C_PAIR, tol=1e-13):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]
    zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])      # n x m loadings
    t0 = time.time(); parts, weights = [], []
    for zi in itertools.product(range(Q), repeat=m):
        z = zl[list(zi)]; w = np.prod(zw[list(zi)])
        mult = np.exp(sigma * G @ z - 0.5 * sigma**2 * (G**2).sum(1))              # mean-one multiplier
        parts.append(annual_mps_given_z(n, mult, c_pair, Ms, tol)); weights.append(w)
    p1 = mps_sum(parts, weights, tol); t_annual = time.time() - t0
    term = p1
    for _ in range(2): term = capped_convolve(term, p1, tol)
    allx = term.contract_product([np.array([0, 0, 0, 0, 1.0])] * n)
    return dict(chi_annual=p1.max_bond, chi_term=term.max_bond, time=time.time() - t0, t_annual=t_annual,
                all_exh=allx, n_terms=Q**m)

if __name__ == "__main__":
    n, Q = 6, 4
    print(f"n={n} countries, Q={Q} levels per latent mode, pairwise shared events kept at base rate")
    print(f"{'m':>2s} {'sigma':>6s} {'Q^m':>6s} {'chi_ann':>7s} {'chi_term':>8s} {'time':>8s} {'P(all exh.)':>12s} {'QAE q @10%':>11s} {'MC paths @10%':>14s}")
    for sigma in (0.5, 1.0, 2.0):
        for m in (0, 1, 2, 3, 4, 5):
            r = latent_model(n, m, Q, sigma)
            a = r['all_exh']
            print(f"{m:2d} {sigma:6.1f} {r['n_terms']:6d} {r['chi_annual']:7d} {r['chi_term']:8d} {r['time']:7.2f}s {a:12.3e} {150/(0.1*np.sqrt(a)):11.2e} {1/(0.01*a):14.2e}")
        print()

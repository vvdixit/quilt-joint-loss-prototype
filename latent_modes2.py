"""
Paper-2 boundary experiment, version 2: latent-field dependence with a polynomial construction.

rate_i(z) = Lambda_i * (1 + sigma * sum_k g_ik * zeta(z_k)) ,  g_ik = cos(pi k x_i), zeta = Gauss-Hermite levels.
Because the rate is additive in the modes, the local gate factorises per mode:
    exp(rate_i(z) (M_i - I)) = exp(Lambda_i (M_i - I)) * prod_k exp(Lambda_i sigma g_ik zeta_k (M_i - I))
so mode k acts on the whole chain as the operator  O_k = sum_q pi_q (x)_i E_ik(q),  an MPO of bond dim Q.
Applying m such MPOs and compressing costs poly(m); the compressed bond dimension chi(m, sigma) is then
a genuine measurement of how much dependence the exact representation has to carry.
Validation: dense conditioning (sum over z) at small n, m.
"""
import numpy as np, itertools, time
from scipy.linalg import expm
from tn_mps import MPS, M_of, capped_convolve, D, L_K, L_T, lam_K, lam_T, C_PAIR
from latent_modes import gauss_hermite_levels, site_params, annual_mps_given_z

def apply_sum_of_products(psi, weights, ops, tol):
    """psi <- sum_q weights[q] * (x)_i ops[q][i]  applied to psi, then compress. ops[q][i]: DxD."""
    n = psi.n; Qn = len(weights); new = []
    for i in range(n):
        A = psi.A[i]; l, _, r = A.shape
        W = np.array([ops[q][i] for q in range(Qn)])          # [q, o, in]
        if i == 0:   B = np.einsum("qoi,lis->loqs", W * np.array(weights)[:, None, None], A).reshape(l, D, Qn * r)
        elif i == n - 1: B = np.einsum("qoi,lis->qlos", W, A).reshape(Qn * l, D, r)
        else:        B = np.einsum("qoi,lis,qp->qlops", W, A, np.eye(Qn)).reshape(Qn * l, D, Qn * r)
        new.append(B)
    psi.A = new; psi.compress(tol)

def latent_model_mpo(n, m, Q, sigma, c_pair=C_PAIR, tol=1e-13, years=3):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]
    zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    assert m == 0 or (1 - sigma * np.abs(G).sum(1) * np.abs(zl).max() > 0).all(), "rates must stay positive"
    t0 = time.time()
    psi = annual_mps_given_z(n, np.ones(n), c_pair, Ms, tol)                      # base rates + pairwise
    for k in range(m):
        ops = [[expm(Ls[i] * sigma * G[i, k] * zl[q] * (Ms[i] - np.eye(D))) for i in range(n)] for q in range(Q)]
        apply_sum_of_products(psi, list(zw), ops, tol)
    chi_annual = psi.max_bond; term = psi
    for _ in range(years - 1): term = capped_convolve(term, psi, tol)
    allx = term.contract_product([np.array([0, 0, 0, 0, 1.0])] * n)
    return dict(chi_annual=chi_annual, chi_term=term.max_bond, time=time.time() - t0, all_exh=allx)

def dense_conditioning(n, m, Q, sigma, c_pair=C_PAIR):
    """Exact mixture over z for small n: sum_z pi(z) * exact term distribution given z."""
    from scaling_n import term as exact_term
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    states = np.array(list(itertools.product(range(D), repeat=n))); idx = {tuple(s): i for i, s in enumerate(states)}
    total = np.zeros(len(states))
    for zi in itertools.product(range(Q), repeat=m):
        z = zl[list(zi)]; w = np.prod(zw[list(zi)]); mult = 1 + sigma * G @ z
        # dense annual via gates on the full vector
        p = np.zeros(len(states)); p[0] = 1.0
        def apply_full(op_sites, op):              # op on sites op_sites (list), acting on full vector
            nonlocal p
            P = p.reshape([D] * n)
            P = np.tensordot(op.reshape([D] * (2 * len(op_sites))), P, axes=(list(range(len(op_sites), 2 * len(op_sites))), op_sites))
            P = np.moveaxis(P, list(range(len(op_sites))), op_sites); p = P.ravel()
        for i in range(n): apply_full([i], expm((Ls[i] * mult[i] - (n - 1) * c_pair) * (Ms[i] - np.eye(D))))
        for i, j in itertools.combinations(range(n), 2): apply_full([i, j], expm(c_pair * (np.kron(Ms[i], Ms[j]) - np.eye(D * D))))
        total += w * exact_term(p, states)
    return total[idx[tuple([4] * n)]]

if __name__ == "__main__":
    print("validation vs dense conditioning (n=4, Q=3):")
    for m, sigma in ((1, 0.3), (2, 0.3), (3, 0.2)):
        r = latent_model_mpo(4, m, 3, sigma); ex = dense_conditioning(4, m, 3, sigma)
        print(f"  m={m} sigma={sigma}: MPS {r['all_exh']:.6e}  dense {ex:.6e}  rel.diff {abs(r['all_exh']-ex)/ex:.1e}  chi_term={r['chi_term']}")
    n, Q = 20, 4
    print(f"\nn={n}, Q={Q}: compressed bond dimension vs number of global latent modes m and dependence strength sigma")
    print(f"{'sigma':>6s} {'m':>2s} {'chi_ann':>7s} {'chi_term':>8s} {'time':>8s} {'P(all exh.)':>12s} {'QAE q @10%':>11s} {'MC @10%':>10s}")
    for sigma in (0.1, 0.2, 0.3):
        for m in (0, 1, 2, 3, 4, 6, 8):
            try:
                r = latent_model_mpo(n, m, Q, sigma)
            except AssertionError as e:
                print(f"{sigma:6.2f} {m:2d}  rates not positive -> skip"); continue
            a = r['all_exh']
            print(f"{sigma:6.2f} {m:2d} {r['chi_annual']:7d} {r['chi_term']:8d} {r['time']:7.1f}s {a:12.3e} {150/(0.1*np.sqrt(a)):11.2e} {1/(0.01*a):10.2e}", flush=True)
        print()

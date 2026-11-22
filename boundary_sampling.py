"""
Sampling methods on the persistent-latent model at the same (m, sigma) points as the TN scan:
Monte Carlo and a latent-tilted importance sampler, target P(at least k of n countries exhausted).
Shows that sampler error does not depend on m (only on the target), while the exact method's cost does.
IQAE query count from the verified amplitude relation (ideal circuit), 150/(delta sqrt(a)).
"""
import numpy as np, itertools, time
from scipy.linalg import expm
from tn_mps import M_of, D, C_PAIR
from latent_modes import gauss_hermite_levels, site_params
from latent_modes3 import persistent_latent_term

def model(n, m, Q, sigma):
    Ls, ws, xs = site_params(n); Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs])
    # per-country 3-year term distribution given rate multiplier: column 0 of exp(3*L*mult*(M-I)); cache per (i, mult)
    def term_dist(i, mult): return expm(3 * Ls[i] * mult * (Ms[i] - np.eye(D)))[:, 0]
    return Ls, Ms, zl, zw, G, term_dist

def exact_ge_k(n, m, Q, sigma, k):
    """count distribution of exhausted countries via TN (reuse persistent_latent_term internals)."""
    from latent_modes3 import persistent_latent_term as plt_
    r = plt_(n, m, Q, sigma)
    return r

def sample_paths(n, m, Q, sigma, N, rng, tilt=0.0):
    """Draw N portfolio outcomes. tilt>0: importance-sample z from a shifted level distribution and the per-country
    exhaustion event; returns indicator of >=k exhausted and weights. Here: tilt z toward +levels (higher rates)."""
    Ls, Ms, zl, zw, G, term_dist = model(n, m, Q, sigma)
    # proposal over levels: q_prop ∝ pi_q * exp(tilt * zl_q)
    qw = zw * np.exp(tilt * zl); qw /= qw.sum()
    zi = rng.choice(Q, size=(N, m), p=qw) if m > 0 else np.zeros((N, 0), int)
    logw = (np.log(zw[zi]) - np.log(qw[zi])).sum(1) if m > 0 else np.zeros(N)
    z = zl[zi]; mult = np.exp(sigma * z @ G.T - 0.5 * sigma**2 * (G**2).sum(1))      # (N, n)
    # per-country exhaustion probability given multiplier: P(a=4) = term_dist(i, mult)[4]; sample a Bernoulli per country
    # (exact per-country conditional; other states are irrelevant to the >=k exhausted target)
    ex = np.zeros((N, n), bool)
    for i in range(n):
        # vectorise over distinct mult values via interpolation on a grid
        grid = np.exp(np.linspace(np.log(mult[:, i].min()) - 1e-9, np.log(mult[:, i].max()) + 1e-9, 64))
        pg = np.array([term_dist(i, g)[4] for g in grid])
        p4 = np.interp(np.log(mult[:, i]), np.log(grid), pg)
        ex[:, i] = rng.random(N) < p4
    return ex.sum(1), np.exp(logw)

if __name__ == "__main__":
    n, Q, k = 16, 4, 4
    rng0 = np.random.default_rng(0)
    print(f"n={n}, target P(>= {k} of {n} exhausted). Sampler RMSE over 10 seeds at 10^6 paths; IQAE queries for 10% from a.")
    print(f"{'sigma':>6s} {'m':>2s} {'TN chi':>6s} {'TN time':>8s} {'a (TN exact)':>13s} {'MC RMSE':>8s} {'IS RMSE':>8s} {'IQAE q@10%':>11s} {'MC paths@10%':>13s}")
    for sigma, ms in ((0.3, (0, 2, 4)), (1.0, (0, 2, 4))):
        for m in ms:
            r = persistent_latent_term(n, m, Q, sigma)
            # exact a for >=k exhausted from the count distribution: recompute via TN internals
            from latent_modes3 import persistent_latent_term as _p
            # persistent_latent_term returns ge_half; need >=k: quick recomputation of count distribution
            import latent_modes3 as L3
            Ls, ws, xs = site_params(n)
            # rebuild term and count distribution
            Ms = [M_of(w) for w in ws]; zl, zw = gauss_hermite_levels(Q)
            G = np.array([[np.cos(np.pi * (kk + 1) * x) for kk in range(m)] for x in xs])
            def terms():
                for zi in itertools.product(range(Q), repeat=m):
                    z = zl[list(zi)]; w = float(np.prod(zw[list(zi)])); mult = np.exp(sigma * G @ z - 0.5 * sigma**2 * (G**2).sum(1))
                    from tn_mps import MPS
                    psi = MPS(n)
                    for i in range(n): psi.apply_local(i, expm(3 * Ls[i] * mult[i] * (Ms[i] - np.eye(D))))
                    yield w, psi
            term = L3.mixture_chunked(terms(), n, 1e-13)
            ind = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in term.A]
            v = np.zeros((1, 1)); v[0, 0] = 1
            for s in range(n):
                A = ind[s]; l, d, rr = A.shape; S = v.shape[1]; new = np.zeros((rr, S + 1))
                for x in range(2): new[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
                v = new
            a = v[0, k:].sum()
            N = 10**6
            mc = np.array([(sample_paths(n, m, Q, sigma, N, np.random.default_rng(s))[0] >= k).mean() for s in range(10)])
            def is_est(s):
                cnt, w = sample_paths(n, m, Q, sigma, N, np.random.default_rng(100 + s), tilt=1.0 if m > 0 else 0.0)
                return ((cnt >= k) * w).mean()
            im = np.array([is_est(s) for s in range(10)])
            f = lambda x: np.sqrt(((x - a) ** 2).mean()) / a
            print(f"{sigma:6.1f} {m:2d} {r['chi']:6d} {r['time']:7.1f}s {a:13.3e} {f(mc):8.1%} {f(im):8.1%} {150/(0.1*np.sqrt(a)):11.1e} {1/(0.01*a):13.1e}", flush=True)

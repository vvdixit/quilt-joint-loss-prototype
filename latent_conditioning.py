"""
Paper 2: are persistent latent factors hard for TARGETS, or only for the full joint MPS?

Same model as latent_modes3 (n = 16, c_pair = 0, rate_i(z) = L_i exp(sigma g_i.z - sigma^2|g_i|^2/2),
g_ik = cos(pi (k+1) x_i), Q-point Gauss-Hermite per mode, persistent over the 3-year term).
Given z the units are independent, so any count target is E_z[ g(z) ] with g(z) a Poisson-binomial
tail computed exactly in O(n^2).  Cost Q^m n^2 on the discrete model, N n^2 by randomised QMC on the
continuous (Gaussian) model.  Also reports the relative variance of g(z), which sets the sample count of
conditional Monte Carlo: N ~ relvar / delta^2, against 1/(delta^2 a) for crude MC and ~1/(delta sqrt a) for QAE.
"""
import numpy as np, itertools, time, math
from scipy.stats import qmc, norm
from tn_mps import M_of, D
from latent_modes import gauss_hermite_levels, site_params

def setup(n, m):
    Ls, ws, xs = site_params(n)
    G = np.array([[np.cos(np.pi * (k + 1) * x) for k in range(m)] for x in xs]).reshape(n, m)
    reach = []                                        # (M^p e0)_cap for p = 0..3
    for w in ws:
        M = M_of(w); v = np.zeros(D); v[0] = 1; r = []
        for p in range(D - 1): r.append(v[D - 1]); v = M @ v
        reach.append(np.array(r))
    return Ls, np.array(reach), G

def p_exhaust(rate3, reach):
    """P(level = cap) after Poisson(rate3) events: 1 + sum_{p<4} e^-r r^p/p! (reach_p - 1)."""
    out = np.ones_like(rate3)
    for p in range(D - 1):
        out += np.exp(-rate3) * rate3 ** p / math.factorial(p) * (reach[..., p] - 1)
    return out

def g_of_z(Z, Ls, reach, G, sigma, years=3):
    """Z: [N, m] -> (P(>= half exhausted | z), P(all exhausted | z)) for each row."""
    n = len(Ls)
    mult = np.exp(sigma * Z @ G.T - 0.5 * sigma ** 2 * (G ** 2).sum(1))
    p = p_exhaust(years * Ls[None, :] * mult, reach[None, :, :])        # [N, n]
    dist = np.zeros((len(Z), n + 1)); dist[:, 0] = 1
    for i in range(n):
        dist[:, 1:] = dist[:, 1:] * (1 - p[:, i:i + 1]) + dist[:, :-1] * p[:, i:i + 1]
        dist[:, 0] *= 1 - p[:, i]
    return dist[:, int(np.ceil(n / 2)):].sum(1), dist[:, n]

def grid(n, m, Q, sigma, chunk=1 << 16):
    Ls, reach, G = setup(n, m); zl, zw = gauss_hermite_levels(Q)
    E = E2 = A = 0.0
    it = itertools.product(range(Q), repeat=m)
    while True:
        idx = np.array(list(itertools.islice(it, chunk)))
        if idx.size == 0: break
        idx = idx.reshape(-1, m); Z = zl[idx]; w = np.prod(zw[idx], axis=1)
        h, a = g_of_z(Z, Ls, reach, G, sigma)
        E += w @ h; E2 += w @ h ** 2; A += w @ a
    return E, E2 / E ** 2 - 1, A

def rqmc(n, m, sigma, N=1 << 14, reps=16, seed=0):
    Ls, reach, G = setup(n, m); est = []
    for r in range(reps):
        U = qmc.Sobol(m, scramble=True, seed=seed + r).random(N)
        h, _ = g_of_z(norm.ppf(U), Ls, reach, G, sigma); est.append(h.mean())
    est = np.array(est); return est.mean(), est.std(ddof=1) / np.sqrt(reps)

if __name__ == "__main__":
    n, Q = 16, 4
    mps_ref = {(1.0, 4): 4.940e-09, (1.0, 5): 1.812e-09, (1.0, 6): 6.139e-10, (1.0, 7): 1.864e-10,
               (0.3, 6): 1.108e-08, (0.6, 6): 4.309e-09, (1.5, 4): 6.355e-10, (1.5, 5): 8.980e-11}
    print(f"n={n}, Q={Q}: exact conditioning on the discrete latent grid, target a = P(>= half exhausted)")
    print(f"{'sigma':>5s} {'m':>3s} {'Q^m':>9s} {'a (conditioning)':>17s} {'MPS mixture':>12s} {'time':>8s} {'relvar g(z)':>12s} "
          f"{'condMC@10%':>11s} {'QAE@10%':>9s} {'MC@10%':>9s}", flush=True)
    for sigma in (0.3, 0.6, 1.0, 1.5):
        for m in (1, 2, 4, 5, 6, 7, 8, 10, 12):
            t0 = time.time(); a, rv, _ = grid(n, m, Q, sigma); dt = time.time() - t0
            ref = mps_ref.get((sigma, m)); refs = f"{ref:12.3e}" if ref else f"{'':>12s}"
            print(f"{sigma:5.1f} {m:3d} {Q**m:9,d} {a:17.6e} {refs} {dt:7.2f}s {rv:12.2e} {rv/0.01:11.1e} "
                  f"{150/(0.1*np.sqrt(a)):9.1e} {1/(0.01*a):9.1e}", flush=True)
        print(flush=True)
    print("continuous Gaussian model: Gauss-Hermite order Q vs scrambled-Sobol RQMC (16 x 2^14 points), sigma = 1.0")
    for m in (4, 7):
        for Qh in (4, 6, 8):
            if Qh ** m > 2e7: continue
            a, _, _ = grid(n, m, Qh, 1.0); print(f"  m={m} GH Q={Qh}: a = {a:.6e}", flush=True)
        t0 = time.time(); a, se = rqmc(n, m, 1.0); print(f"  m={m} RQMC: a = {a:.6e} +- {se:.1e} ({time.time()-t0:.1f} s)", flush=True)
    for m in (10, 20, 50):
        t0 = time.time(); a, se = rqmc(n, m, 1.0); print(f"  m={m} RQMC: a = {a:.6e} +- {se:.1e} ({time.time()-t0:.1f} s)", flush=True)

"""
Sensitivity of the pool's tail to every shock rate, exactly, from the same forward-backward pass (review 5, 14 Nov 2026).

tw_alloc's backward pass already computes the adjoint of every factor, dG/d(factor), at every generating-function point.
The shock priors pi_e(k) and the regions' own-event factors are factors, so the derivative of the pool-loss pmf with
respect to every shock rate mu_e and every own rate lambda_i costs one contraction per factor on top of the pass:
   dG/dmu_e     = sum_k adj_e(k, z) d pi_e(k)/dmu_e,       d pi_k / d mu = t (pi_{k-1} - pi_k) (k < c),  t pi_{c-1} (k = c)
   dG/dlambda_i = sum_K adj_i(K, z) [t (M_i - I) v_i(K)] . z^(u x)
and an inverse FFT gives dp(s)/dtheta for all s.  With the marginals held fixed (raising mu_e lowers the own rate of every
region it hits by the same amount), d/dmu_e|marg = d/dmu_e - sum_{i in S_e} d/dlambda_i.  The TVaR derivative follows
with the VaR held at its value (valid wherever the VaR does not jump):
   dTVaR = (sum_{s > v} s dp(s) + v dF(v)) / (1 - alpha).
This is reverse-mode differentiation of an exact sum-product (Darwiche 2003; in finance, adjoint methods: Giles &
Glasserman 2006).  Validated against central finite differences of exact passes.  Compared with the likelihood-ratio
(score-function) estimator of the same gradients from plain event simulation (Hong & Liu 2009 for the CVaR form), which
also gets every gradient from one set of draws.

Usage: OMP_NUM_THREADS=1 python3 sensitivity_exact.py > sensitivity_exact.txt
"""
import math, time, sys
import numpy as np
from complexity import tw_alloc
from hetero_benchmark import tail_measures, ALPHA

def _dpi(lam, ce, t):
    pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(ce)]
    d = [t * ((pi[k - 1] if k else 0.0) - pi[k]) for k in range(ce)] + [t * pi[ce - 1]]
    return np.array(d)

def grad_pass(obj, marginals_fixed=True):
    """one forward-backward pass: p, w (as tw_alloc), dp/dmu_e (m x h) and dp/dlambda_i (n x h); with marginals_fixed,
    the shock derivatives are taken with every hit region's own rate lowered by the same amount."""
    base = getattr(obj, "base", obj); n = base.n; t = base.t
    shocks = [(list(S), mu) for S, mu in base.shocks if len(S) > 0]
    h = int(sum(c * u for c, u in zip(base.caps, base.unit))) + 1; H = 1 << max(1, (h - 1).bit_length()); kall = np.arange(H // 2 + 1)
    dGm = np.zeros((len(shocks), len(kall)), complex); dGl = np.zeros((n, len(kall)), complex)
    dpis = [_dpi(t * mu, max(base.caps[i] for i in S), t) for S, mu in shocks]
    dv = []
    for i in range(n):
        c = base.caps[i]; M = base.M(i); v = base.region_vectors(i); dv.append([t * (M - np.eye(c + 1)) @ x for x in v])
    def hook(s0, ks, F, adj, reg):
        nz = len(ks)
        for e in range(len(shocks)):                                   # shock priors are the first factors, in order
            dGm[e, s0:s0 + nz] = np.einsum("kz,k->z", adj[e], dpis[e])
        for i, (fid, gw) in reg.items():
            c, u = base.caps[i], base.unit[i]; x = np.arange(c + 1); zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H)
            dg = np.array([dv[i][K] @ zp for K in range(c + 1)])
            if gw.ndim == 2:
                dg = dg[[min(y, c) for y in range(F[fid][1].shape[0])]]; dGl[i, s0:s0 + nz] = np.einsum("xz,xz->z", adj[fid], dg)
            else:
                dGl[i, s0:s0 + nz] = adj[fid] * dg[0]
    p, w, info = tw_alloc(obj, order="minfill", chunk="auto", hook=hook)
    dpm = np.fft.irfft(np.conj(dGm), n=H, axis=1)[:, :h]; dpl = np.fft.irfft(np.conj(dGl), n=H, axis=1)[:, :h]
    if marginals_fixed:
        for e, (S, mu) in enumerate(shocks): dpm[e] -= dpl[S].sum(0)
    return p, w, dpm, dpl, info

def dtvar(p, dp):
    """derivative of the atom-split TVaR (in loss units) for each row of dp, VaR held fixed."""
    F = np.cumsum(p); v = int(np.searchsorted(F, ALPHA - 1e-15)); s = np.arange(len(p))
    return ((dp[:, v + 1:] * s[v + 1:]).sum(1) + v * dp[:, :v + 1].sum(1)) / (1 - ALPHA)

def lr_gradients(pool, N, rng):
    """plain event simulation with score functions: every shock's marginal-preserving TVaR derivative from one set of draws.
    dTVaR/dtheta = E[(L - v)^+ S_theta] / (1 - alpha), S the score of the term's event counts."""
    n = pool.n; t = pool.t; own = np.array(pool.own); cnt_own = np.empty((N, n), np.int32)
    for i in range(n): cnt_own[:, i] = rng.poisson(t * own[i], N)
    cnt = cnt_own.copy(); K = []
    for S, mu in pool.shocks:
        k = rng.poisson(t * mu, N); K.append(k)
        for i in S: cnt[:, i] += k
    X = np.zeros((N, n), np.int32)
    for i in range(n):
        cdf = np.cumsum(pool.sev[i]); c = pool.caps[i]; tot = np.zeros(N, np.int32)
        for j in range(int(cnt[:, i].max())):
            m = cnt[:, i] > j; tot[m] += np.searchsorted(cdf, rng.random(int(m.sum())) * cdf[-1]) + 1
        X[:, i] = np.minimum(tot, c)
    L = (X * np.asarray(pool.unit)).sum(1); v = np.sort(L)[int(math.ceil(ALPHA * N)) - 1]; ex = np.maximum(L - v, 0).astype(float)
    sl = cnt_own / np.maximum(own, 1e-300) - t                         # own-rate scores
    g = np.array([(ex * ((k / mu - t) - sl[:, S].sum(1))).mean() for (S, mu), k in zip(pool.shocks, K)]) / (1 - ALPHA)
    return g

if __name__ == "__main__":
    from complexity import Pool
    from allocation_benchmark2 import make
    from chain_order import best_representation
    cpu = time.process_time
    print("1. validation: one-pass gradients vs central finite differences of exact passes (marginals fixed), 4 random pools")
    for g, st, size, seed in (("coast", "strong", "10", 10), ("coast", "weak", "30", 31), ("grid", "strong", "4x4", 2), ("india", "weak", "36", 3)):
        pool = make(g, st, size, seed); obj, kind, _ = best_representation(pool)
        p, w, dpm, dpl, _ = grad_pass(obj); worst = 0.0
        for e in range(0, len(pool.shocks), max(1, len(pool.shocks) // 6)):
            S, mu = pool.shocks[e]; hstep = 1e-5 * mu; ps = []
            for sgn in (1, -1):
                sh = [list(x) for x in pool.shocks]; sh[e] = [S, mu + sgn * hstep]; own = list(pool.own)
                for i in S: own[i] -= sgn * hstep
                q = Pool(pool.caps, own, pool.sev, [tuple(x) for x in sh], t=pool.t, unit=pool.unit); ps.append(tw_alloc(q, order="minfill", chunk="auto")[0])
            fd = (ps[0] - ps[1]) / (2 * hstep); worst = max(worst, float(np.abs(fd - dpm[e]).max() / np.abs(fd).max()))
        print(f"   {g} {st} {size} ({kind}): max relative difference over sampled shocks {worst:.1e}", flush=True)
    print("\n2. every shock's TVaR elasticity (mu_e dTVaR/dmu_e / TVaR, marginals fixed): one exact pass vs finite differences vs likelihood ratio")
    for g, st, size, seed in (("coast", "strong", "100", 100), ("coast", "strong", "300", 300), ("india", "strong", "36", 1), ("grid", "strong", "6x6", 1)):
        pool = make(g, st, size, seed); m = len(pool.shocks)
        c = cpu(); obj, kind, _ = best_representation(pool); p, w, dpm, dpl, info = grad_pass(obj); t_grad = cpu() - c
        c = cpu(); tw_alloc(obj, order="minfill", chunk="auto"); t_pass = cpu() - c
        v, tv = tail_measures(p); mus = np.array([mu for S, mu in pool.shocks]); dT = dtvar(p, dpm); el = mus * dT / tv
        top = np.argsort(-el)[:3]; R = 8; Nmc = 200_000; rng = np.random.default_rng(7); c = cpu()
        G = np.array([lr_gradients(pool, Nmc, rng) for _ in range(R)]); t_mc = (cpu() - c) / R
        rmse = np.sqrt(((G - dT) ** 2).mean(0)); rel = rmse / np.abs(dT); need = np.median(rel) ** 2 / 0.1 ** 2 * t_mc
        print(f"   {g} {st} {size}: {m} shocks; gradient pass {t_grad:.2f} s (plain pass {t_pass:.2f} s; finite differences ~{2 * m * t_pass:.0f} s); "
              f"TVaR {tv * 10:.1f}m; elasticities median {np.median(el):.4f}, sum {el.sum():.3f}, top three {', '.join(f'{el[j]:.4f}' for j in top)} "
              f"(shocks {', '.join(str(pool.shocks[j][0]) for j in top)}) | likelihood ratio, 2e5 draws: {t_mc:.2f} s, rel. RMSE median {np.median(rel):.2f} "
              f"-> 10% on the median shock in ~{need:.0f} s", flush=True)
    print("\n3. the allocation Jacobian dA_i/dmu_e (every region x every shock, marginals fixed) by central differences of exact passes")
    from sensitivity_benchmark import bumped
    for g, st, size, seed in (("coast", "strong", "30", 30), ("coast", "strong", "100", 100), ("india", "strong", "36", 1)):
        pool = make(g, st, size, seed); obj, kind, _ = best_representation(pool); m = len(pool.shocks); n = pool.n
        p, w, _ = tw_alloc(obj, order="minfill", chunk="auto"); v0, tv0, A0 = tail_measures(p, w); J = np.zeros((n, m)); c = cpu(); jumps = 0
        for e in range(m):
            S, mu = pool.shocks[e]; hstep = 1e-4 * mu; As = []
            for sgn in (1, -1):
                sh = list(pool.shocks); sh[e] = (S, mu + sgn * hstep); own = list(pool.own)
                for i in S: own[i] -= sgn * hstep
                q = Pool(pool.caps, own, pool.sev, sh, t=pool.t, unit=pool.unit)
                qq = q if kind == "chain" else type(obj)(q, obj.leaves)
                pp, ww, _ = tw_alloc(qq, order="minfill", chunk="auto"); vv, tt, AA = tail_measures(pp, ww); As.append(AA); jumps += vv != v0
            J[:, e] = (As[0] - As[1]) / (2 * hstep)
        t_J = cpu() - c; mus = np.array([mu for S, mu in pool.shocks]); E = J * mus[None, :] / A0[:, None]    # elasticities
        own_e = np.array([sum(E[i, e] for e in range(m) if i in pool.shocks[e][0]) for i in range(n)])
        oth_e = E.sum(1) - own_e
        print(f"   {g} {st} {size}: {n} x {m} Jacobian in {t_J:.1f} s ({2 * m} exact passes; VaR moved in {jumps} of them); elasticity of a region's "
              f"allocation to the shocks that hit it: median {np.median(own_e):+.3f}, to all other shocks: median {np.median(oth_e):+.3f}; largest single "
              f"|elasticity| {np.abs(E).max():.3f}; TVaR elasticity to all shock rates together {(J.sum(0) * mus).sum() / tv0:+.3f}", flush=True)

"""
Monte Carlo baselines for the TVaR (Euler) allocation of capped multi-region pools (Section 4.2), engineered to the
same standard as the exact pass after review 3 (7 Nov 2026): half-spectrum (real FFT) loss axis, prefix/suffix
products, ratio tables precomputed.  The previous version (full complex FFT, O(|touched|^2 H) per configuration) is
kept as mc_baselines_v1.py; on the same configurations both give the same estimate to rounding.

 strat   conditional Monte Carlo on the shock counts, stratified on the number T of shock events (review 2).  Given the
         shock counts the regions are independent, so each sampled shock configuration contributes its exact conditional
         loss pmf and every region's exact conditional weights E[u_i X_i 1{L = s} | k].  Strata T = 0 and T = 1 are
         computed exactly; T >= 2 is sampled.  In the Fourier domain the conditional pgf is the no-shock baseline
         B(z) = prod_i Q_i(0; z) times R_i(K_i; z) = Q_i(K_i; z)/Q_i(0; z) for the regions a configuration touches, so a
         configuration costs O(|touched| H).
 is      the same with importance sampling inside the T >= 2 stratum: shock means mu_e are tilted to mu_e' (uniformly,
         mu' = kappa mu, or per shock by ce_tilt), each configuration is weighted by prod_e (mu_e / mu_e')^{k_e}, and the
         weights are self-normalised so the stratum keeps its exact mass (a mass error moves the discrete VaR by a step).
 ce_tilt cross-entropy tilt toward the pool tail (Rubinstein & Kroese 2004; the Poisson-mean update is
         mu_e' = E[g k_e] / E[g], g = P(pool loss >= VaR | shock counts), from a pilot sample), floored at mu_e so every
         likelihood ratio is at most one.
Each returns the loss pmf and the allocation weights w_i(s), from which tail_measures gives VaR, TVaR and A_i.
"""
import math
import numpy as np

def setup(pool):
    n = pool.n; caps = pool.caps; u = pool.unit
    h = int(sum(c * w for c, w in zip(caps, u))) + 1; H = 1 << max(1, (h - 1).bit_length()); k = np.arange(H // 2 + 1)
    Q, dQ = [], []
    for i in range(n):
        v = np.array(pool.region_vectors(i)); x = np.arange(caps[i] + 1)
        zp = np.exp(-2j * np.pi * np.outer(u[i] * x, k) / H)
        Q.append(v @ zp); dQ.append((v * (u[i] * x)) @ zp)
    Q0 = np.array([q[0] for q in Q]); dQ0 = np.array([d[0] for d in dQ])
    assert np.abs(Q0).min() > 1e-3, "no-shock baseline too close to zero for the ratio trick"
    return dict(n=n, h=h, H=H, Q0=Q0, dQ0=dQ0, B=np.prod(Q0, axis=0), R=[q / q[0] for q in Q], D=[d / q[0] for q, d in zip(Q, dQ)],
                hits=[list(S) for S, _ in pool.shocks], mus=np.array([mu for _, mu in pool.shocks]) * pool.t, caps=list(caps))

class _Acc:
    def __init__(self, st):
        self.st = st; kk = len(st["B"]); self.P = np.zeros(kk, complex)
        self.Paff = np.zeros((st["n"], kk), complex); self.Waff = np.zeros((st["n"], kk), complex)
    def add(self, aff, c):                                  # aff: region -> capped shock count K > 0; c: weight
        st = self.st; B = st["B"]
        if not aff: self.P += c * B; return
        idx = list(aff); rats = [st["R"][i][aff[i]] for i in idx]
        pre = [c * B]                                       # pre[a] = c B prod_{b < a} R_b
        for r in rats: pre.append(pre[-1] * r)
        Ps = pre[-1]; self.P += Ps; suf = None
        for a in range(len(idx) - 1, -1, -1):               # suf = prod_{b > a} R_b
            i = idx[a]; self.Paff[i] += Ps
            self.Waff[i] += (pre[a] if suf is None else pre[a] * suf) * st["D"][i][aff[i]]
            suf = rats[a] if suf is None else suf * rats[a]
    def result(self):
        st = self.st; W = st["dQ0"] / st["Q0"] * (self.P[None, :] - self.Paff) + self.Waff
        return np.fft.irfft(self.P, st["H"])[:st["h"]], np.fft.irfft(W, st["H"], axis=1)[:, :st["h"]]

def _config(st, events):
    K = {}; hits = st["hits"]; caps = st["caps"]
    for e in events:
        for i in hits[e]: K[i] = min(K.get(i, 0) + 1, caps[i])
    return K

def _pois(lam, j):
    return np.exp(-lam + j * math.log(lam) - np.array([math.lgamma(x + 1) for x in j]))

def _sample(st, mq, N, rng):
    """N draws of the shock events in the T >= 2 stratum under shock means mq; returns per-draw event lists and
    log likelihood ratios sum_events log(mu_e / mq_e) (zero when mq = mu)."""
    Lq = float(mq.sum()); j = np.arange(2, int(max(80, 10 * Lq + 40)))
    pj = _pois(Lq, j); pj /= pj.sum(); T = rng.choice(j, size=N, p=pj)
    ev = np.minimum(np.searchsorted(np.cumsum(mq) / Lq, rng.random(int(T.sum()))), len(mq) - 1)
    starts = np.concatenate(([0], np.cumsum(T)[:-1]))
    lr = np.add.reduceat(np.log(st["mus"] / mq)[ev], starts) if not np.allclose(mq, st["mus"]) else np.zeros(N)
    evl = ev.tolist()
    return [evl[s:s + t] for s, t in zip(starts.tolist(), T.tolist())], lr

def estimate(st, N, rng, kappa=1.0, tilt=None):
    """kappa = 1, tilt None: stratified conditional MC; otherwise importance sampling in the T >= 2 stratum with shock
    means kappa * mu or tilt (an array of per-shock means)."""
    mus = st["mus"]; Lam = mus.sum(); acc = _Acc(st)
    acc.add({}, math.exp(-Lam))
    for e in range(len(mus)): acc.add(_config(st, [e]), math.exp(-Lam) * mus[e])
    pi2 = 1 - math.exp(-Lam) * (1 + Lam)
    mq = kappa * mus if tilt is None else np.asarray(tilt)
    draws, lr = _sample(st, mq, N, rng); w = np.exp(lr - lr.max())
    counts = {}
    for evs, wj in zip(draws, w.tolist()):
        key = tuple(sorted(_config(st, evs).items())); counts[key] = counts.get(key, 0.0) + wj
    tot = float(w.sum())                                    # self-normalised: the stratum keeps its exact mass pi2
    for key, c in counts.items(): acc.add(dict(key), pi2 * c / tot)
    return acc.result(), len(counts)

def ce_tilt(st, N0, rng, alpha=0.995, iters=2, kappa0=2.0):
    """per-shock cross-entropy tilt toward {pool loss >= VaR}; two iterations of N0 pilot draws from kappa0 * mu."""
    mus = st["mus"]; mq = kappa0 * mus; B = st["B"]; H = st["H"]; h = st["h"]
    for _ in range(iters):
        (p, _w), _ = estimate(st, N0, rng, tilt=mq); v = int(np.searchsorted(np.cumsum(p), alpha - 1e-15))
        draws, lr = _sample(st, mq, N0, rng); w = np.exp(lr - lr.max()); g_of = {}
        num = np.zeros(len(mus)); den = 0.0
        for evs, wj in zip(draws, w.tolist()):
            key = tuple(sorted(_config(st, evs).items()))
            if key not in g_of:
                Ps = B.copy()
                for i, K in key: Ps = Ps * st["R"][i][K]
                g_of[key] = float(np.fft.irfft(Ps, H)[v:h].sum())
            g = wj * g_of[key]; den += g
            for e in evs: num[e] += g
        if den <= 0: break
        mq = np.maximum(num / den, mus)
    return mq

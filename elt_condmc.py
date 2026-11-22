"""
Conditional Monte Carlo for an event-loss table (15 Nov 2026), the engineered baseline for india_full_exact.py: draw only the
counts of the multi-unit vectors; given them the units are independent and each unit's level law (own events, exactly) is
shifted by its steps, so the loss pgf and every allocation pgf follow exactly per draw (product over units at H points,
prefix/suffix products, half-spectrum FFT).  Stratified on N = number of multi-unit events: the N = 0 stratum is computed
exactly once; draws are conditional on N >= 1 (truncated Poisson), weighted by P(N >= 1).
"""
import math, time
import numpy as np
from hetero_benchmark import tail_measures

def setup(epool, multi_vecs, multi_rates):
    n = epool.n; caps = epool.caps; u = epool.unit; h = int(sum(c * uu for c, uu in zip(caps, u))) + 1
    H = 1 << max(1, (h - 1).bit_length()); z = np.exp(2j * np.pi * np.arange(H // 2 + 1) / H)
    G, Gw = [], []
    for i in range(n):
        c = caps[i]; st = epool.start(i); gi, gwi = [], []
        for Y in range(c + 1):
            pm = np.zeros(c + 1)
            for x, pr in enumerate(st): pm[min(x + Y, c)] += pr
            x = np.arange(c + 1); zp = z[None, :] ** (u[i] * x[:, None])
            gi.append(pm @ zp); gwi.append((pm * u[i] * x) @ zp)
        G.append(np.array(gi)); Gw.append(np.array(gwi))
    return dict(n=n, h=h, H=H, G=G, Gw=Gw, V=np.asarray(multi_vecs), r=np.asarray(multi_rates), T=epool.t, caps=np.array(caps))

def _pgf(st, Y):
    n = st["n"]; Gs = np.array([st["G"][i][Y[i]] for i in range(n)]); Ws = np.array([st["Gw"][i][Y[i]] for i in range(n)])
    one = np.ones((1, Gs.shape[1]), complex)
    pre = np.cumprod(np.vstack([one, Gs[:-1]]), 0)                     # prod_{j<i} G_j
    suf = np.cumprod(np.vstack([one, Gs[::-1][:-1]]), 0)[::-1]           # prod_{j>i} G_j
    return pre[-1] * Gs[-1], Ws * pre * suf

def estimate(st, M, rng):
    lam = st["r"].sum() * st["T"]; q = st["r"] / st["r"].sum(); p0 = math.exp(-lam)
    Z = np.zeros(st["n"], int); Psi0, W0 = _pgf(st, Z); Psi = p0 * Psi0; W = p0 * W0
    # N >= 1 by inversion of the truncated Poisson
    ks = np.arange(1, 60); pk = np.array([math.exp(-lam) * lam ** k / math.factorial(k) for k in ks]); pk /= pk.sum()
    Ns = rng.choice(ks, size=M, p=pk); acc_P = 0; acc_W = 0
    for N in Ns:
        idx = rng.choice(len(q), size=N, p=q); Y = np.minimum(st["V"][idx].sum(0), st["caps"])
        a, b = _pgf(st, Y); acc_P = acc_P + a; acc_W = acc_W + b
    Psi = Psi + (1 - p0) * acc_P / M; W = W + (1 - p0) * acc_W / M
    p = np.fft.irfft(np.conj(Psi), n=st["H"])[:st["h"]]; w = np.fft.irfft(np.conj(W), n=st["H"], axis=1)[:, :st["h"]]
    return tail_measures(p, w)

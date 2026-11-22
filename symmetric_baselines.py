"""
Section 4.4 / Paper 1 Section 5.3: the symmetric all-pairs benchmark pool (exact_baselines.params) against
 1. the exact lumped method (lumped_exact.py), which is polynomial because the pool is symmetric: timing n = 4..16;
 2. multivariate FFT on an extended lattice {0..K}^n of uncapped totals (Vernic 2018 compares it with recursion):
    joint pgf evaluated on the (K+1)^n grid of roots of unity, inverse FFT, caps folded; aliasing error vs exact;
 3. the compressed MPS (direct exp(tG), bench_final.mps_direct) at cutoffs 1e-15 and 1e-13: relative error on
    P(all exhausted) and on P(>= 3 exhausted) against the lumped exact values, n = 9..16.
One thread.
"""
import time, math
import numpy as np
from exact_baselines import params
from lumped_exact import lumped
from bench_final import mps_direct, exhausted_count
C, T = 4, 3.0

def fft_capped(n, K):
    own, ws, cp = params(n); w = [np.asarray(x) for x in ws]
    z = np.exp(2j * np.pi * np.arange(K + 1) / (K + 1))
    phis = []
    for i in range(n):
        ph = sum(w[i][k - 1] * z ** k for k in range(1, len(w[i]) + 1)); sh = [1] * n; sh[i] = K + 1; phis.append(ph.reshape(sh))
    S1 = sum(phis); S2 = sum(p * p for p in phis)
    logP = T * (sum(o * (p - 1) for o, p in zip(own, phis)) + cp * ((S1 * S1 - S2) / 2 - n * (n - 1) / 2))
    f = np.fft.fftn(np.exp(logP)).real / (K + 1) ** n            # P(w^a) = sum_x f(x) w^(ax): forward DFT / N = pmf, aliased mod K+1
    return float(f[(slice(C, None),) * n].sum())

if __name__ == "__main__":
    ex = {}
    print("1. exact lumped method (states, time) and the MPS against it")
    for n in (4, 5, 6, 7, 8, 9, 10, 12, 14, 16):
        t0 = time.perf_counter(); a, N, mass, cnt = lumped(n); dt = time.perf_counter() - t0; ex[n] = a
        line = f"  n={n:2d}: lumped exact {N:6d} states {dt:7.2f} s  P(all) {a:.6e}  P(>=3) {cnt[3:].sum():.6e}"
        if n >= 9:
            for tol in (1e-15, 1e-13):
                c = exhausted_count(mps_direct(n, tol=tol))
                line += f" | MPS {tol:.0e}: rel.err P(all) {c[n]/a-1:+.1e}, P(>=3) {c[3:].sum()/cnt[3:].sum()-1:+.1e}"
        print(line, flush=True)
    print("2. multivariate FFT on the extended lattice {0..K}^n (aliasing), one thread")
    for K, ns in ((8, (4, 5, 6, 7)), (16, (4, 5))):
        for n in ns:
            t0 = time.perf_counter(); a = fft_capped(n, K); dt = time.perf_counter() - t0
            print(f"  K={K:2d} n={n}: {(K+1)**n:>10d} grid points  {dt:7.3f} s  P(all) {a:.6e}  rel.err {a/ex[n]-1:+.1e}", flush=True)

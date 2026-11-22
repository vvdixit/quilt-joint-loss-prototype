"""
Proposition 9 beyond Delta = 3: binary pools with shocks on the vertices of a random Delta-regular graph (each shock
hits Delta regions, each region hit by two shocks), no own events, shock term probability p.
Checks the Kahn-Zhao bound a <= p^m (2(1+lambda)^Delta - 1)^(m/(2 Delta)), lambda = (1-p)/p, and compares the QAE
query lower bound log2(1/sqrt a) with the width of exact elimination (log2 of its largest table, min-fill order).
"""
import math
import numpy as np
from complexity import binary_vertex_pool, tw_solve

def regular(m, d, rng):
    while True:
        st = rng.permutation(np.repeat(np.arange(m), d)); E = [tuple(sorted((int(st[2 * i]), int(st[2 * i + 1])))) for i in range(m * d // 2)]
        if all(a != b for a, b in E) and len(set(E)) == len(E): return E

if __name__ == "__main__":
    rng = np.random.default_rng(9)
    print(f"{'Delta':>5s} {'m':>3s} {'p':>5s} | {'a = P(all exhausted)':>20s} {'Kahn-Zhao bound':>15s} {'holds':>5s} | {'log2(1/sqrt a)':>14s} {'elimination width':>17s} {'QAE / exact (bits)':>18s}")
    for d in (3, 4, 5, 6):
        for m in (12, 24, 36):
            if m * d % 2: continue
            E = regular(m, d, rng)
            for p in (0.05, 0.14, 0.25, 0.35):
                lam = (1 - p) / p
                a, info = tw_solve(binary_vertex_pool(m, E, [p] * m), "all", order="minfill"); a = float(a[0])
                bound = p ** m * (2 * (1 + lam) ** d - 1) ** (m / (2 * d))
                q = -0.5 * math.log2(a)
                print(f"{d:5d} {m:3d} {p:5.2f} | {a:20.3e} {bound:15.3e} {str(a <= bound * (1 + 1e-12)):>5s} | {q:14.1f} {info['width']:17.1f} {q - info['width']:+18.1f}", flush=True)

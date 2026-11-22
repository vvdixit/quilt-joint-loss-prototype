"""Theorem 13, step 1: a Poisson pair shock of mean lam is approximated by M independent 0/1 copies of probability lam/M.
P(all exhausted) under the split model vs the Poisson model, small graphs, caps 2-4, own events, unit and ADB severities."""
import itertools, math
import numpy as np
from complexity import Pool, tw_solve
from tn_mps import lam_K, L_K
graphs = {"triangle": (3, [(0, 1), (1, 2), (0, 2)]), "square": (4, [(0, 1), (1, 2), (2, 3), (0, 3)]), "K4": (4, list(itertools.combinations(range(4), 2)))}
print(f"{'graph':>8s} {'c':>2s} {'sev':>4s} | " + " ".join(f"{'M=' + str(M):>10s}" for M in (2, 8, 32, 128)) + "   (relative difference, split vs Poisson)")
for name, (V, E) in graphs.items():
    for c in (2, 3, 4):
        for sev_name in ("unit", "ADB"):
            sev = [[1.0] + [0.0] * (c - 1)] * V if sev_name == "unit" else ([np.asarray(lam_K / L_K)] * V if c == 4 else None)
            if sev is None: continue
            lam, own = 0.3, 0.05
            ref, _ = tw_solve(Pool([c] * V, [own] * V, sev, [(e, lam) for e in E], 1.0), "all")
            row = []
            for M in (2, 8, 32, 128):
                p = lam / M; mu = -math.log(1 - p)
                split = Pool([c] * V, [own] * V, sev, [(e, mu) for e in E for _ in range(M)], 1.0, binary=True)
                a, _ = tw_solve(split, "all", order="minfill"); row.append(abs(float(a[0]) / float(ref[0]) - 1))
            print(f"{name:>8s} {c:2d} {sev_name:>4s} | " + " ".join(f"{r:10.2e}" for r in row), flush=True)

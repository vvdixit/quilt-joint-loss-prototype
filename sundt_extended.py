"""Extended-lattice (tail-bucket) variant of the Sundt recursion: positive recursion on {0..K}^n,
P(all exhausted) = sum_{x in {c..K}^n} f(x).  No inclusion-exclusion, no cancellation, but a
truncation error and a (K+1)^n lattice.  Compare to the truncation-free reference."""
import sys, time, math, itertools
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from exact_baselines import params, sundt_capped, targets_from_dense, C, YEARS, D

REF = {2: 1.862642e-03, 3: 8.089259e-05, 4: 3.133087e-06, 5: 1.402935e-07, 6: 5.448732e-09}

def sundt_extended(n, K, t=YEARS):
    own, ws, cp = params(n)
    atoms = {}
    def add(y, r):
        if max(y) > K: return
        atoms[y] = atoms.get(y, 0.0) + r
    total = 0.0
    for u in range(n):
        total += own[u]
        for s in range(1, D):
            y = [0] * n; y[u] = s; add(tuple(y), own[u] * ws[u][s - 1])
    for i, j in itertools.combinations(range(n), 2):
        total += cp
        for a in range(1, D):
            for b in range(1, D):
                y = [0] * n; y[i] = a; y[j] = b
                add(tuple(y), cp * ws[i][a - 1] * ws[j][b - 1])
    shape = (K + 1,) * n
    N = (K + 1) ** n
    pts = np.array(np.unravel_index(np.arange(N), shape)).T
    lev = pts.sum(1)
    strides = np.array([(K + 1) ** (n - 1 - a) for a in range(n)])
    f = np.zeros(N); f[0] = math.exp(-t * total)
    Y = np.array(list(atoms.keys())); R = np.array(list(atoms.values()))
    Yl = Y.sum(1); Yflat = Y @ strides
    order = np.argsort(lev, kind="stable")
    bounds = np.searchsorted(lev[order], np.arange(1, lev.max() + 2))
    for s in range(1, lev.max() + 1):
        idx = order[bounds[s - 1]:bounds[s]]; P = pts[idx]; acc = np.zeros(len(idx))
        for y, r, yl, yf in zip(Y, R, Yl, Yflat):
            if yl > s: continue
            ok = (P >= y).all(1)
            if ok.any(): acc[ok] += yl * r * f[idx[ok] - yf]
        f[idx] = t * acc / s
    f = f.reshape(shape)
    tail = f[(slice(C, K + 1),) * n].sum()
    return tail, f.sum(), f

if __name__ == "__main__":
    own, ws, cp = params(2)
    print("rates n=2: own", own, "cp", cp, "3yr total per unit", 3 * (own + cp))
    print(f"{'n':>2s} {'K':>3s} {'lattice':>10s} {'time s':>8s} {'P(all) ext':>14s} {'rel.err':>10s} {'mass<=K':>14s} {'incl-excl rel.err':>18s}")
    for n in (2, 3, 4, 5):
        g = sundt_capped(n); a_ie, _ = targets_from_dense(g)
        ie_err = a_ie / REF[n] - 1
        for K in (4, 6, 8, 10, 12, 16, 20, 24, 32):
            if (K + 1) ** n > 3e7: break
            t0 = time.time(); tail, mass, _ = sundt_extended(n, K); dt = time.time() - t0
            print(f"{n:2d} {K:3d} {(K+1)**n:10d} {dt:8.3f} {tail:14.6e} {tail/REF[n]-1:10.1e} {mass:14.10f} {ie_err:18.1e}", flush=True)

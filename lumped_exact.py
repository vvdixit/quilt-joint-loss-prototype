"""Exact method for the symmetric all-pairs benchmark pool (exact_baselines.params: regions alternate two types,
every pair shares at the same rate).  The joint law is invariant under permutations within each type, so the chain
lumps exactly onto occupancy counts per (type, level): O(n^8) states.  Exact uniformisation on the lumped chain (all
terms nonnegative, no cancellation).  Returns P(all exhausted) and the distribution of the number exhausted.
(Pointed out in review, 7 Nov 2026.)"""
import sys, time, math, itertools
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sp
from exact_baselines import params

D = 5; C = 4; T = 3.0

def compositions(total, parts):
    if parts == 1:
        yield (total,); return
    for i in range(total + 1):
        for rest in compositions(total - i, parts - 1):
            yield (i,) + rest

def lumped(n):
    own, ws, cp = params(n)
    nK = (n + 1) // 2; nT = n // 2
    oK, oT = own[0], own[1] if n > 1 else own[0]
    wK, wT = np.asarray(ws[0]), np.asarray(ws[1])
    SK = list(compositions(nK, D)); ST = list(compositions(nT, D))
    states = [(a, b) for a in SK for b in ST]
    idx = {s: i for i, s in enumerate(states)}
    N = len(states)
    rows, cols, vals = [], [], []
    def mv(occ, a, k):
        o = list(occ); o[a] -= 1; o[min(a + k, C)] += 1; return tuple(o)
    for i, (sK, sT) in enumerate(states):
        occ = [list(sK), list(sT)]
        types = [(0, oK, wK), (1, oT, wT)]
        # own events
        for t, o, w in types:
            for a in range(C):
                if occ[t][a] == 0: continue
                for k in range(1, 5):
                    r = o * occ[t][a] * w[k - 1]
                    if r == 0: continue
                    new = [tuple(occ[0]), tuple(occ[1])]
                    new[t] = mv(new[t], a, k)
                    rows.append(idx[tuple(new)]); cols.append(i); vals.append(r)
        # pair events between distinct regions (unordered pairs)
        cells = [(t, a) for t in (0, 1) for a in range(D) if occ[t][a] > 0]
        for x in range(len(cells)):
            for y in range(x, len(cells)):
                (t1, a1), (t2, a2) = cells[x], cells[y]
                if x == y:
                    npairs = occ[t1][a1] * (occ[t1][a1] - 1) / 2
                else:
                    npairs = occ[t1][a1] * occ[t2][a2]
                if npairs == 0: continue
                w1 = types[t1][2]; w2 = types[t2][2]
                for k in range(1, 5):
                    for l in range(1, 5):
                        r = cp * npairs * w1[k - 1] * w2[l - 1]
                        if r == 0: continue
                        new = [tuple(occ[0]), tuple(occ[1])]
                        new[t1] = mv(new[t1], a1, k)
                        new[t2] = mv(new[t2], a2, l)
                        j = idx[tuple(new)]
                        if j == i: continue  # already exhausted: self-loop
                        rows.append(j); cols.append(i); vals.append(r)
    Q = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    out = np.asarray(Q.sum(axis=0)).ravel()
    Lam = out.max() * 1.0001
    P = Q / Lam + sp.diags(1 - out / Lam)          # nonnegative stochastic matrix
    v = np.zeros(N); v[idx[(tuple([0]*C+[nK]) if False else (nK,0,0,0,0), (nT,0,0,0,0))]] = 1.0
    res = np.zeros(N); k = 0; pk = math.exp(-Lam * T); acc = 0
    while acc < 1 - 1e-17 or k < 5:
        res += pk * v; acc += pk
        k += 1; v = P @ v; pk *= Lam * T / k
        if k > 2000: break
    full = idx[((0, 0, 0, 0, nK), (0, 0, 0, 0, nT))]
    count = np.zeros(n + 1)
    for (sK, sT), i in idx.items(): count[sK[C] + sT[C]] += res[i]
    return res[full], N, res.sum(), count

REF = {5: 1.4029e-07, 8: 9.4970e-12, 9: 4.2606e-13, 10: 1.6564e-14}
if __name__ == "__main__":
    for n in (5, 8, 9, 10, 12):
        t0 = time.perf_counter(); a, N, mass, _ = lumped(n); dt = time.perf_counter() - t0
        rel = f"{a / REF[n] - 1:+.1e}" if n in REF else ""
        print(f"n={n:3d} lumped states {N:8d} time {dt:7.2f}s  P(all exhausted) {a:.5e}  vs dense ref {rel}  mass {mass:.15f}", flush=True)

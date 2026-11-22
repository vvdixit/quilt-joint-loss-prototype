"""
Paper II, Section 5 (time-boxed attempt at the open case): pairwise shocks with Poisson counts and NO own events (q = 0).

Target: P(all regions exhausted) = P(every region v has sum_{e at v} k_e >= c), k_e ~ Poisson(lam) independent, one
shock per edge of the region graph.  Theorem 1's route splits each count into M rare Bernoulli copies and bounds the
influence matrix of the copies; own events kept the influences small.  Here we measure, without own events, the
influence of one copy on all others in the limit M -> infinity, where it is M-free:
    S_e = sum_{e'} | E[k_e' | one extra event forced on e] - E[k_e'] |   (under the measure conditioned on the target),
the row sum of the copies' influence matrix (a spectral-independence proxy).  Counts are capped at c, which is exact for
the target, and the expectations of the uncapped counts are carried by the top state (E[k 1{k >= c}]).
Exact sum-product elimination on cycles, ladders, random cubic graphs and square grids, caps c = 1..4.

Run: python3 q0_influence.py > q0_influence.txt
"""
import sys, os, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import poisson
from complexity import _eliminate_minfill

LET = [chr(97 + k) for k in range(26)] + [chr(65 + k) for k in range(26)]

def order_of(dom, scopes):
    rec = []; _eliminate_minfill(dom, {k: set(s) for k, s in scopes.items()}, lambda v, f, n: rec.append(v)); return rec

def contract(factors, order):
    facs = list(factors)
    for v in order:
        inv = [f for f in facs if v in f[0]]; facs = [f for f in facs if v not in f[0]]
        if not inv: continue
        allv = list(dict.fromkeys(u for f in inv for u in f[0])); L = {u: LET[k] for k, u in enumerate(allv)}
        out = [u for u in allv if u != v]
        facs.append((out, np.einsum(",".join("".join(L[u] for u in f[0]) for f in inv) + "->" + "".join(L[u] for u in out),
                                    *[f[1] for f in inv])))
    return float(np.prod([f[1] for f in facs]))

def laws(lam, c):
    j = np.arange(c); pi = poisson.pmf(j, lam); P = np.append(pi, 1 - pi.sum())
    G = np.append(j * pi, lam - (j * pi).sum())                                  # E[k 1{capped = j}]
    Pp = np.zeros(c + 1); Pp[1:c] = pi[:c - 1]; Pp[c] = 1 - pi[:c - 1].sum()      # law of min(1 + K, c)
    Gp = np.zeros(c + 1); Gp[1:c] = (j[:c - 1]) * pi[:c - 1]                      # E[K 1{min(1+K,c) = j}], K = the other events
    Gp[c] = lam - (j[:c - 1] * pi[:c - 1]).sum()
    return P, G, Pp, Gp

def influence(edges, n, lam, c):
    m = len(edges); dom = {e: c + 1 for e in range(m)}
    inc = {v: [e for e, (a, b) in enumerate(edges) if v in (a, b)] for v in range(n)}
    vf = []
    for v in range(n):
        d = len(inc[v]); idx = np.indices((c + 1,) * d).sum(0); vf.append((inc[v], (idx >= c).astype(float)))
    scopes = {k: f[0] for k, f in enumerate(vf)}; order = order_of(dom, scopes)
    lam = np.broadcast_to(np.asarray(lam, float), (m,)); LW = [laws(l, c) for l in lam]   # per-edge rates allowed
    def Z(override):
        return contract(vf + [([e], override.get(e, LW[e][0])) for e in range(m)], order)
    Z0 = Z({}); E0 = np.array([Z({e: LW[e][1]}) for e in range(m)]) / Z0
    S = np.zeros(m); Zp_all = []
    for e in range(m):
        Zp = Z({e: LW[e][2]}); Zp_all.append(Zp)
        Ep = np.array([Z({e: LW[e][3]}) if f == e else Z({e: LW[e][2], f: LW[f][1]}) for f in range(m)]) / Zp
        S[e] = np.abs(Ep - E0).sum()
    return Z0, S.max(), float(np.mean(Zp_all) / Z0)

def cycle(n): return [(i, (i + 1) % n) for i in range(n)], n
def ladder(L): return [(i, i + 1) for i in range(L - 1)] + [(L + i, L + i + 1) for i in range(L - 1)] + [(i, L + i) for i in range(L)], 2 * L
def grid(L): return [(r * L + q, r * L + q + 1) for r in range(L) for q in range(L - 1)] + [(r * L + q, (r + 1) * L + q) for r in range(L - 1) for q in range(L)], L * L
def cubic(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        st = [v for v in range(n) for _ in range(3)]; rng.shuffle(st); E = [tuple(sorted(st[k:k + 2])) for k in range(0, len(st), 2)]
        if all(a != b for a, b in E) and len(set(E)) == len(E): return E, n

if __name__ == "__main__":
    lams = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    print("max_e S_e: influence row sum of one Poisson copy on all others (M -> infinity), measure conditioned on all exhausted")
    print(f"{'graph':>18s} {'c':>2s} | " + " ".join(f"{'lam=' + str(l):>10s}" for l in lams))
    for c in (1, 2, 3, 4):
        for name, (E, n) in [("cycle 8", cycle(8)), ("cycle 16", cycle(16)), ("cycle 32", cycle(32)),
                             ("ladder 2x6", ladder(6)), ("ladder 2x12", ladder(12)),
                             ("cubic 10", cubic(10, 1)), ("cubic 16", cubic(16, 2)), ("grid 3x3", grid(3)), ("grid 4x4", grid(4))]:
            if c >= 3 and name in ("cubic 16", "grid 4x4", "cycle 32"): continue
            vals = [influence(E, n, l, c)[1] for l in lams]
            print(f"{name:>18s} {c:2d} | " + " ".join(f"{v:10.3f}" for v in vals), flush=True)
    # two minimal patterns tie on an even cycle when the rates alternate at the ratio that equalises their weights:
    # c = 2: (1,1) against (2,0) at lam_a = 2 lam_b; c = 4: (2,2) against (3,1) at lam_a = 1.5 lam_b
    print("\nalternating rates on even cycles (lam_b = base rate), max_e S_e")
    print(f"{'c, ratio':>18s} {'base':>6s} | " + " ".join(f"{'n=' + str(k):>8s}" for k in (8, 16, 32, 64)))
    for c, ratio in ((2, 1.0), (2, 2.0), (4, 1.0), (4, 1.5)):
        for base in (0.01, 0.1):
            vals = []
            for nn in (8, 16, 32, 64):
                E, n = cycle(nn); lamv = [base * (ratio if e % 2 == 0 else 1.0) for e in range(nn)]
                vals.append(influence(E, n, lamv, c)[1])
            print(f"{'c=' + str(c) + ', ' + str(ratio):>18s} {base:6.2f} | " + " ".join(f"{v:8.3f}" for v in vals), flush=True)

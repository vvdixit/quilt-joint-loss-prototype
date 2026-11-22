"""
Rare-shock limit of capped pairwise shocks (no own events, unit severities, caps c).
Claim: if G has a c-factor with multiplicity (x in N^E with every weighted degree exactly c), then
    P(all exhausted) = e^(-lam |E|) lam^(c n/2) [ Z0 + O(lam) ],   Z0 = sum_x prod_e 1/x_e!  = PM(G^(c)) / (c!)^n,
where G^(c) is the c-blow-up (each vertex -> c copies, each edge -> complete bipartite K_{c,c} between the copies) and
PM counts perfect matchings.  Checked on small graphs: elimination at small lam vs Z0 by enumeration and PM(G^(c)) by brute force.
"""
import itertools, math
import numpy as np
from complexity import Pool, tw_solve

def Z0(V, E, c):
    tot = 0.0
    for x in itertools.product(range(c + 1), repeat=len(E)):
        deg = [0] * V
        for (a, b), k in zip(E, x): deg[a] += k; deg[b] += k
        if all(d == c for d in deg): tot += math.prod(1 / math.factorial(k) for k in x)
    return tot

def pm_blowup(V, E, c):
    nodes = [(v, i) for v in range(V) for i in range(c)]; idx = {u: k for k, u in enumerate(nodes)}
    adj = [[False] * len(nodes) for _ in nodes]
    for a, b in E:
        for i in range(c):
            for j in range(c): adj[idx[(a, i)]][idx[(b, j)]] = adj[idx[(b, j)]][idx[(a, i)]] = True
    N = len(nodes); memo = {}
    def count(mask):                                     # perfect matchings of the unmatched set, by lowest vertex
        if mask == (1 << N) - 1: return 1
        if mask in memo: return memo[mask]
        i = next(k for k in range(N) if not mask >> k & 1); tot = 0
        for j in range(i + 1, N):
            if not mask >> j & 1 and adj[i][j]: tot += count(mask | 1 << i | 1 << j)
        memo[mask] = tot; return tot
    return count(0)

graphs = {"triangle": (3, [(0, 1), (1, 2), (0, 2)]), "square": (4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
          "K4": (4, list(itertools.combinations(range(4), 2))), "prism": (6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]),
          "K3,3": (6, [(a, b) for a in range(3) for b in range(3, 6)])}
print(f"{'graph':>8s} {'c':>2s} | {'Z0 (enumeration)':>16s} {'PM(G^(c))/(c!)^n':>17s} | " + " ".join(f"{'ratio at lam=' + str(l):>17s}" for l in (1e-2, 1e-3, 1e-4)))
for name, (V, E) in graphs.items():
    for c in (1, 2, 3):
        if (c * V) % 2: continue
        z0 = Z0(V, E, c); pm = pm_blowup(V, E, c) / math.factorial(c) ** V if c * V <= 18 else float("nan")
        ratios = []
        for lam in (1e-2, 1e-3, 1e-4):
            pool = Pool([c] * V, [0.0] * V, [[1.0]] * V, [(e, lam) for e in E], 1.0)
            a, _ = tw_solve(pool, "all"); ratios.append(float(a[0]) / (math.exp(-lam * len(E)) * lam ** (c * V / 2) * z0) if z0 > 0 else float("nan"))
        print(f"{name:>8s} {c:2d} | {z0:16.6f} {pm:17.6f} | " + " ".join(f"{r:17.6f}" for r in ratios), flush=True)

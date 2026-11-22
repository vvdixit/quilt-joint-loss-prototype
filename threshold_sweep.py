"""
Rarity threshold (combined paper, Section 6): binary pools in which every region lies in one seismic zone and one
flood basin.  Zones and basins are the shocks; each shock hits 3 regions and each region is hit by 2 shocks, so the
shock interaction graph is a random bipartite 3-regular graph G (m shocks, 3m/2 regions).  Every shock occurs in the
term with probability p.  P(all regions exhausted) = p^m Z_G(lambda), lambda = (1 - p)/p (complexity.py), and the
uniqueness threshold for degree 3 is lambda_c = 4, i.e. p_c = 1/(1 + lambda_c) = 0.2: rarer shocks are past it.

Measured:
 1. exact P(all exhausted) by elimination (complexity.tw_solve) where the width allows;
 2. Glauber dynamics for the conditional law of the non-occurring shocks given 'all exhausted' (the hard-core
    measure): the number of sweeps to tunnel from the all-zones phase to balance, capped;
 3. an annealed MCMC estimator of P(all exhausted) at a fixed budget, against the exact value.
"""
import math, sys, time
import numpy as np
from complexity import binary_vertex_pool, tw_solve, plan

def bipartite_cubic(h, rng):
    """random bipartite 3-regular simple graph on zones 0..h-1 and basins h..2h-1 (configuration model)."""
    while True:
        perm = rng.permutation(3 * h); E = sorted(set((s // 3, h + perm[s] // 3) for s in range(3 * h)))
        if len(E) == 3 * h: return E

def glauber_tunnel(h, E, lam, rng, cap):
    m = 2 * h; nb = [[] for _ in range(m)]
    for a, b in E: nb[a].append(b); nb[b].append(a)
    occ = [v < h for v in range(m)]; zones, basins = h, 0; acc = lam / (1 + lam)
    for sweep in range(1, cap + 1):
        vs = rng.integers(0, m, m); us = rng.random(m)
        for v, u in zip(vs.tolist(), us.tolist()):
            new = (u < acc) and not any(occ[w] for w in nb[v])
            if new != occ[v]:
                occ[v] = new
                if v < h: zones += 1 if new else -1
                else: basins += 1 if new else -1
        if zones <= basins: return sweep
    return cap

def annealed_estimate(h, E, lam, rng, stages=40, samples=200, gap=2, burn=50):
    """Z(lam) = prod_j Z(l_{j+1})/Z(l_j), l_j = lam * j/J; each ratio = E_{l_j}[(l_{j+1}/l_j)^{|I|}] by Glauber."""
    m = 2 * h; nb = [[] for _ in range(m)]
    for a, b in E: nb[a].append(b); nb[b].append(a)
    occ = [False] * m; size = 0
    levels = [lam * j / stages for j in range(stages + 1)]
    def run(l, sweeps):
        nonlocal size
        acc = l / (1 + l)
        for _ in range(sweeps):
            vs = rng.integers(0, m, m); us = rng.random(m)
            for v, u in zip(vs.tolist(), us.tolist()):
                new = (u < acc) and not any(occ[w] for w in nb[v])
                if new != occ[v]: occ[v] = new; size += 1 if new else -1
    # Z(l_1) relative to the free product (1 + l_1)^m: ratio E_free[1{independent}] is near 1 for small l_1; use
    # the identity Z(l_1) = (1 + l_1)^m * P_free(I independent), P_free estimated by direct sampling.
    l1 = levels[1]; draws = rng.random((4000, m)) < l1 / (1 + l1)
    ok = np.ones(4000, bool)
    for a, b in E: ok &= ~(draws[:, a] & draws[:, b])
    logZ = m * math.log(1 + l1) + math.log(max(ok.mean(), 1e-300))
    for j in range(1, stages):
        l, lnext = levels[j], levels[j + 1]; run(l, burn); acc = 0.0
        for _ in range(samples): run(l, gap); acc += (lnext / l) ** size
        logZ += math.log(acc / samples)
    return logZ

if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    ps = (0.5, 0.35, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05)
    print("rarity threshold: degree 3, lambda_c = 4, p_c = 0.2 (shocks rarer than p_c are past the threshold)\n")
    print("1-2. exact P(all exhausted) and Glauber tunnelling time (sweeps, median over 5 graphs; capped)")
    cap = {24: 20000, 48: 20000, 96: 10000, 192: 5000}
    for m in (24, 48, 96, 192):
        h = m // 2; graphs = [bipartite_cubic(h, rng) for _ in range(5)]
        row = []
        for p in ps:
            lam = (1 - p) / p; t = [glauber_tunnel(h, E, lam, rng, cap[m]) for E in graphs]
            med = int(np.median(t)); row.append(f"{med}{'+' if med >= cap[m] else ''}")
        pool = binary_vertex_pool(m, graphs[0], [0.1] * m)
        w = math.log2(plan(pool, "all"))
        print(f"  m={m:3d} shocks, {3*h:3d} regions (elimination width {w:4.1f} bits): " + "  ".join(f"p={p}: {r}" for p, r in zip(ps, row)), flush=True)
    print("\n3. annealed MCMC estimate of P(all exhausted) at a fixed budget vs exact (5 graphs, m = 48)")
    h = 24; graphs = [bipartite_cubic(h, rng) for _ in range(5)]
    for p in ps:
        lam = (1 - p) / p; errs = []; ex_all = []
        for E in graphs:
            ex, _ = tw_solve(binary_vertex_pool(2 * h, E, [p] * (2 * h)), "all"); ex = float(ex[0])
            est = math.exp(2 * h * math.log(p) + annealed_estimate(h, E, lam, rng)); errs.append(est / ex - 1); ex_all.append(ex)
        print(f"  p={p:5.2f} (lambda={lam:5.2f}): exact P(all) ~ {np.median(ex_all):.2e}; estimator rel. error median {np.median(errs):+.1%}, "
              f"range [{min(errs):+.1%}, {max(errs):+.1%}]", flush=True)

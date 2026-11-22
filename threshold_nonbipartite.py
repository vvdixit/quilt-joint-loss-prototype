"""
Non-bipartite version of Section 6.3: binary pools with shocks on the vertices of a random 3-regular graph (the family
of Theorem 5, NP-hard to approximate below p = 0.2), regions on its edges, no own events.
 1. Glauber dynamics for the absent shocks given 'all exhausted' (hard-core law, activity (1-p)/p): integrated
    autocorrelation time of the number of absent shocks, in sweeps (Sokal's window), median over graphs;
 2. the fixed-budget annealed estimator of P(all exhausted) against the exact value (min-fill elimination).
"""
import math
import numpy as np
from complexity import binary_vertex_pool, tw_solve
from prop9_degree import regular
from threshold_sweep import annealed_estimate

def glauber_series(m, E, lam, rng, sweeps, burn):
    nb = [[] for _ in range(m)]
    for a, b in E: nb[a].append(b); nb[b].append(a)
    occ = [False] * m; size = 0; acc = lam / (1 + lam); out = []
    for sw in range(burn + sweeps):
        vs = rng.integers(0, m, m); us = rng.random(m)
        for v, u in zip(vs.tolist(), us.tolist()):
            new = (u < acc) and not any(occ[w] for w in nb[v])
            if new != occ[v]: occ[v] = new; size += 1 if new else -1
        if sw >= burn: out.append(size)
    return np.array(out, float)

def tau_int(x, c=6):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); acf = np.fft.irfft(f * np.conj(f))[:n]; acf /= acf[0]
    tau = 1.0
    for t in range(1, n):
        tau += 2 * acf[t]
        if t >= c * tau: break
    return tau

if __name__ == "__main__":
    rng = np.random.default_rng(31)
    ps = (0.5, 0.35, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05)
    print("non-bipartite random 3-regular shock graphs; threshold p = 0.2\n1. integrated autocorrelation time of the number of absent shocks (sweeps), median of 4 graphs")
    for m in (24, 48, 96, 192):
        graphs = [regular(m, 3, rng) for _ in range(4)]; row = []
        for p in ps:
            lam = (1 - p) / p; t = [tau_int(glauber_series(m, E, lam, rng, 4000, 400)) for E in graphs]; row.append(f"{np.median(t):7.1f}")
        print(f"  m={m:3d} ({3 * m // 2:3d} regions): " + "  ".join(f"p={p}: {r}" for p, r in zip(ps, row)), flush=True)
    print("\n2. annealed MCMC estimate of P(all exhausted) at a fixed budget vs exact (5 graphs, m = 48)")
    graphs = [regular(48, 3, rng) for _ in range(5)]
    for p in ps:
        lam = (1 - p) / p; errs = []
        for E in graphs:
            ex, _ = tw_solve(binary_vertex_pool(48, E, [p] * 48), "all", order="minfill"); ex = float(ex[0])
            # annealed_estimate expects the bipartite layout (h, E) only through m = 2h and the edge list
            est = math.exp(48 * math.log(p) + annealed_estimate(24, E, lam, rng)); errs.append(est / ex - 1)
        print(f"  p={p:5.2f}: rel. error median {np.median(errs):+.1%}, range [{min(errs):+.1%}, {max(errs):+.1%}]", flush=True)

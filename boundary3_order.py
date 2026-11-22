"""Boundary III fairness check: does a better unit ordering rescue the random-network contagion model?
Exact dense state at n = 8; max cut rank under the given order, reverse Cuthill-McKee, and the best of
500 random orderings plus a greedy swap search.  Also rare-tail targets and MC / QAE sample counts."""
import numpy as np, itertools
from scipy.sparse.csgraph import reverse_cuthill_mckee
import scipy.sparse as sp
from boundary3 import dense_state, couplings, D, C

def rank_under(p, order, tau=1e-13):
    q = np.transpose(p, order); n = p.ndim; r = []
    for j in range(1, n):
        sv = np.linalg.svd(q.reshape(D ** j, -1), compute_uv=False); r.append(int((sv > tau * sv[0]).sum()))
    return max(r)

def best_order(p, tries=500, seed=0):
    n = p.ndim; rng = np.random.default_rng(seed); best = (rank_under(p, list(range(n))), list(range(n)))
    for _ in range(tries):
        o = list(rng.permutation(n)); r = rank_under(p, o)
        if r < best[0]: best = (r, o)
    improved = True
    while improved:                                  # greedy pairwise swaps from the best found
        improved = False
        for a, b in itertools.combinations(range(n), 2):
            o = best[1].copy(); o[a], o[b] = o[b], o[a]; r = rank_under(p, o)
            if r < best[0]: best = (r, o); improved = True
    return best

if __name__ == "__main__":
    n = 8
    c = couplings(n, "rand"); g = sp.csr_matrix(((c + c.T) > 0).astype(float))
    rcm = list(reverse_cuthill_mckee(g, symmetric_mode=True))
    print(f"random network n={n}: edges (i <- j) = {[(i, j) for i in range(n) for j in range(n) if c[i, j]]}", flush=True)
    print(f"{'beta':>5s} {'given':>6s} {'RCM':>5s} {'best searched':>13s} {'max possible':>12s} {'P(>=4 exh.)':>12s} {'P(all exh.)':>12s} "
          f"{'MC@10%':>9s} {'QAE@10%':>9s}", flush=True)
    for beta in (1.0, 3.0, 10.0, 30.0):
        p = dense_state(n, beta, "rand")
        cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
        a = p[cnt >= n // 2].sum(); aall = p[cnt == n].sum()
        r0 = rank_under(p, list(range(n))); r1 = rank_under(p, rcm); rb, ob = best_order(p)
        print(f"{beta:5.0f} {r0:6d} {r1:5d} {rb:13d} {D**(n//2):12d} {a:12.3e} {aall:12.3e} {1/(0.01*a):9.1e} {150/(0.1*np.sqrt(a)):9.1e}", flush=True)
    print("\nsame for nearest-neighbour and pool-wide contagion (given order):", flush=True)
    for kind in ("nn", "all"):
        for beta in (1.0, 10.0):
            p = dense_state(n, kind=kind, beta=beta); cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
            a = p[cnt >= n // 2].sum()
            print(f"  {kind:4s} beta={beta:4.0f}: rank {rank_under(p, list(range(n)))}, P(>=4 exh.) {a:.3e}", flush=True)

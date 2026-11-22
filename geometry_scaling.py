"""
Tractable side, by geometry: exact elimination cost of the ADB-calibrated earthquake pool (caps 4, three-year term,
Kyrgyz / Tajik parameter sets alternating) as the pool grows, for three shock geometries.
  chain   regions on a line, fatal shocks on every window of 3 neighbours (Paper 1's local shocks)   -> linear in n
  grid    regions on a k x k map, fatal shocks on every 2 x 2 block of neighbours                     -> exp(O(sqrt n))
  random  n regions, n shocks each hitting 3 regions chosen at random (long-range links)              -> exp(O(n))
Each shock carries the bilateral shared rate spread over its members, and own rates are reduced so every region
keeps its ADB marginal.  The chain is also checked against Paper 1's exact MPS (local_shocks.py).
"""
import sys, math, time
import numpy as np
from complexity import Pool, tw_solve, plan
from tn_mps import L_K, L_T, lam_K, lam_T, C_PAIR, D
from local_shocks import build as mps_build, exhausted_count

C = D - 1; T = 3.0

def pool_from_shocks(n, sets):
    cover = np.zeros(n)
    for S in sets: cover[list(S)] += 1
    L = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    sev = [np.asarray(lam_K / L_K if i % 2 == 0 else lam_T / L_T, float) for i in range(n)]
    shocks = [(S, C_PAIR / len(S)) for S in sets]                         # each shock: the pair rate split over members
    own = L - np.array([sum(C_PAIR / len(S) for S in sets if i in S) for i in range(n)])
    assert (own > 0).all(), "own rate negative"
    return Pool([C] * n, list(own), sev, shocks, T)

def chain(n): return pool_from_shocks(n, [list(range(a, a + 3)) for a in range(n - 2)])

def grid(k):
    idx = lambda r, c: r * k + c
    return pool_from_shocks(k * k, [[idx(r, c), idx(r + 1, c), idx(r, c + 1), idx(r + 1, c + 1)] for r in range(k - 1) for c in range(k - 1)])

def random_net(n, seed=1):
    rng = np.random.default_rng(seed)
    return pool_from_shocks(n, [sorted(rng.choice(n, 3, replace=False)) for _ in range(n)])

if __name__ == "__main__":
    LIMIT = 2e7
    print("check: elimination vs Paper 1's exact MPS for the chain (window 3, mu = C_PAIR/3)")
    for n in (10, 30, 100):
        # Paper 1's chain uses mu = C_PAIR / 3 per window: identical to pool_from_shocks with |S| = 3
        cnt, info = tw_solve(chain(n), "count"); ref = exhausted_count(mps_build(n))
        c3, _ = tw_solve(chain(n), "count", kcap=3); assert abs(c3[3] - ref[3:].sum()) < 1e-14
        print(f"  n={n:4d}: max |elimination - MPS| over the exhaustion-count distribution = {np.max(np.abs(cnt - ref)):.1e}", flush=True)
    print(f"\n{'geometry':>8s} {'n':>5s} {'largest factor':>15s} {'width (bits)':>12s} {'time (s)':>9s} {'P(>=3 exhausted)':>17s}")
    for geo, sizes, make in (("chain", (10, 30, 100, 300, 1000), chain), ("grid", (2, 3, 4, 5, 6, 7, 8), grid),
                             ("random", (6, 8, 10, 12, 14, 16, 18, 20, 24, 28), random_net)):
        for s in sizes:
            pool = make(s); size = plan(pool, "count") * 4
            if size > LIMIT:
                print(f"{geo:>8s} {pool.n:5d} {size:15.2e} {math.log2(size):12.1f}   (beyond {LIMIT:.0e} entries: not run)", flush=True); continue
            cnt, info = tw_solve(pool, "count", kcap=3)
            print(f"{geo:>8s} {pool.n:5d} {info['entries']:15.2e} {info['width']:12.1f} {info['time']:9.2f} {cnt[3]:17.3e}", flush=True)

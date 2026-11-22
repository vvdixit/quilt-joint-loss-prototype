"""
A real two-dimensional geography for the combined paper (Section 6.2): a parametric earthquake-type pool over India's
36 states and union territories, on the adjacency derived from geoBoundaries IND ADM1 (india_adjacency.py).
Every unit gets the ADB Kyrgyz earthquake marginal (caps of 4 quarter steps, three-year term) for illustration.
Shock families (fatal, independent severities), own rates reduced so every unit keeps its marginal:
  pairs          one shock per bordering pair, rate kappa * L
  pairs+triples  plus one shock per mutually-bordering triple, rate kappa * L
  neighbourhood  one shock per unit hitting it and all its neighbours, rate kappa * L (a disk-like regional event)
Reported: exact elimination width and time, the matrix-product bound for the best of several linear orders
(shocks straddling the worst cut), and P(>= k units exhausted) against independence.
Usage: .venv/bin/python3 -I india_pool.py data/india/geoBoundaries-IND-ADM1_simplified.geojson
"""
import sys, os, math, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from india_adjacency import load, adjacency
from complexity import Pool, tw_solve, plan
from tn_mps import L_K, lam_K, D

C = D - 1; T = 3.0

def centroids(path):
    d = json.load(open(path)); out = []
    for f in d["features"]:
        g = f["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        pts = np.array([p for poly in polys for p in poly[0]]); out.append(pts.mean(0))
    return np.array(out)

def families(n, edges):
    nb = {i: set() for i in range(n)}
    for a, b in edges: nb[a].add(b); nb[b].add(a)
    pairs = [sorted(e) for e in edges]
    triples = [sorted(t) for t in itertools.combinations(range(n), 3) if all(v in nb[u] for u, v in itertools.combinations(t, 2))]
    hoods = [sorted({i} | nb[i]) for i in range(n) if nb[i]]
    return {"pairs": pairs, "pairs+triples": pairs + triples, "neighbourhood": hoods}

def pool(n, sets, kappa):
    shocks = [(S, kappa * L_K) for S in sets]; own = np.full(n, L_K)
    for S, mu in shocks: own[S] -= mu
    assert (own > 0).all(), f"own rate negative: min {own.min():.4f}"
    return Pool([C] * n, list(own), [np.asarray(lam_K / L_K)] * n, shocks, T)

def straddle(order, sets):
    pos = {u: k for k, u in enumerate(order)}
    spans = [(min(pos[u] for u in S), max(pos[u] for u in S)) for S in sets]
    return max(sum(1 for a, b in spans if a <= cut < b) for cut in range(len(order) - 1))

if __name__ == "__main__" and len(sys.argv) == 2:
    path = sys.argv[1]; units = load(path); names = [u[0] for u in units]; n = len(units)
    edges = list(adjacency(units).keys()); cen = centroids(path)
    fam = families(n, edges)
    orders = {"longitude": list(np.argsort(cen[:, 0])), "latitude": list(np.argsort(cen[:, 1])),
              "lon+lat": list(np.argsort(cen[:, 0] + cen[:, 1])), "lon-lat": list(np.argsort(cen[:, 0] - cen[:, 1]))}
    print(f"India: {n} units, {len(edges)} bordering pairs, {len(fam['pairs+triples']) - len(fam['pairs'])} mutually-bordering triples")
    print(f"{'family':>14s} {'kappa':>6s} {'shocks':>6s} {'max per unit':>12s} | {'MPS bound: straddling (best order)':>34s} | {'elimination width':>17s} {'time':>7s} | "
          f"{'P(>=3 exh.)':>11s} {'indep.':>9s} {'P(>=6 exh.)':>11s} {'indep.':>9s}")
    for name, kappa in (("pairs", 0.05), ("pairs+triples", 0.03), ("neighbourhood", 0.05)):
        sets = fam[name]; per = max(sum(1 for S in sets if u in S) for u in range(n))
        best = min((straddle(o, sets), k) for k, o in orders.items())
        p = pool(n, sets, kappa); size = plan(p, "count") * 7
        if size > 3e7:
            print(f"{name:>14s} {kappa:6.2f} {len(sets):6d} {per:12d} | {best[0]:3d} shocks ({best[1]}), bond <= 5^{best[0]} | "
                  f"{math.log2(size / 7):12.1f} bits  (not run)", flush=True); continue
        cnt, info = tw_solve(p, "count", kcap=6)
        ind, _ = tw_solve(Pool([C] * n, [L_K] * n, [np.asarray(lam_K / L_K)] * n, [], T), "count", kcap=6)
        print(f"{name:>14s} {kappa:6.2f} {len(sets):6d} {per:12d} | {best[0]:3d} shocks ({best[1]}), bond <= 5^{best[0]} | "
              f"{info['width']:12.1f} bits {info['time']:6.1f}s | {cnt[3:].sum():11.3e} {ind[3:].sum():9.3e} {cnt[6]:11.3e} {ind[6]:9.3e}", flush=True)

def mps_count(n, sets, kappa, order, tol=1e-13):
    """Paper 1's compressed MPS on the same pool, sites in the given order; returns P(#exhausted = k) and peak bond."""
    from tn_full import GMPS
    from cross_peril import apply_shock
    from tn_mps import M_of
    import cross_peril
    pos = {u: k for k, u in enumerate(order)}
    M = M_of(np.asarray(lam_K / L_K)); X = [M] * n
    own = np.full(n, L_K)
    for S in sets: own[S] -= kappa * L_K
    psi = GMPS([C + 1] * n)
    for u in range(n): psi.apply_local(pos[u], expm(T * own[u] * (M - np.eye(C + 1))))
    peak = 1
    for S in sets:
        apply_shock(psi, sorted(pos[u] for u in S), kappa * L_K, 1.0, X, tol); peak = max(peak, psi.max_bond)
    v = np.ones((1, 1))
    for A in psi.A:
        S_ = v.shape[1]; new = np.zeros((A.shape[2], S_ + 1))
        new[:, :S_] += np.einsum("ls,lxr->rs", v, A[:, :C, :]); new[:, 1:] += np.einsum("ls,lr->rs", v, A[:, C, :]); v = new
    return v[0], peak

def run_all(path):
    from scipy.linalg import expm as _e
    units = load(path); names = [u[0] for u in units]; n = len(units)
    edges = list(adjacency(units).keys()); cen = centroids(path); fam = families(n, edges)
    order = list(np.argsort(cen[:, 0] - cen[:, 1]))
    print(f"\nexact elimination (min-fill order) and compressed MPS (sites ordered by longitude - latitude, cutoff 1e-13)")
    print(f"{'model':>30s} | {'width':>6s} {'time':>7s} | {'P(>=3 exh.)':>11s} {'P(>=6 exh.)':>11s} | {'MPS bond':>8s} {'MPS time':>8s} {'MPS P(>=3)':>11s} {'rel. diff':>9s}")
    ind_bin = None
    for caps, label in ((1, "binary payouts"), (4, "caps of 4 quarter steps")):
        for name, kappa in (("pairs", 0.05), ("neighbourhood", 0.05), ("pairs+triples", 0.03)):
            sets = fam[name]
            if caps == 1:
                own = np.full(n, L_K)
                for S in sets: own[S] -= kappa * L_K
                p = Pool([1] * n, list(own), [[1.0]] * n, [(S, kappa * L_K) for S in sets], T)
            else:
                p = pool(n, sets, kappa)
            size = plan(p, "count", order="minfill") * 7
            row = f"{name + ', ' + label:>30s} | "
            if size > 6e7:
                row += f"{math.log2(size / 7):6.1f}  (exact not run) |{'':>25s}|"
                cnt = None
            else:
                cnt, info = tw_solve(p, "count", kcap=6, order="minfill")
                row += f"{info['width']:6.1f} {info['time']:6.1f}s | {cnt[3:].sum():11.3e} {cnt[6]:11.3e} | "
            if caps == 4:
                t0 = time.perf_counter(); full, peak = mps_count(n, sets, kappa, order); tm = time.perf_counter() - t0
                p3 = full[3:].sum()
                row += f"{peak:8d} {tm:7.1f}s {p3:11.3e} " + (f"{abs(p3 - cnt[3:].sum()) / cnt[3:].sum():9.1e}" if cnt is not None else f"{'':>9s}")
            print(row, flush=True)
        indep = Pool([caps] * n, [L_K] * n, [[1.0]] * n if caps == 1 else [np.asarray(lam_K / L_K)] * n, [], T)
        ci, _ = tw_solve(indep, "count", kcap=6)
        print(f"{'independent, ' + label:>30s} |{'':>15s} | {ci[3:].sum():11.3e} {ci[6]:11.3e} |", flush=True)

import time
from scipy.linalg import expm
if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "all":
    run_all(sys.argv[1])

"""
Validation of the compressed MPS on the India pools (caps of 4 quarter steps) against exact elimination.
 1. southern sub-map (Andhra Pradesh, Goa, Karnataka, Kerala, Maharashtra, Puducherry, Tamil Nadu, Telangana): every
    family, exact min-fill elimination vs compressed MPS, max |difference| over the exhaustion-count distribution;
 2. whole of India, neighbourhood shocks: exact elimination with a counter saturating at 3, vs the MPS's 0.1524;
 3. whole of India, pairs and pairs+triples: the MPS's P(>= 3), P(>= 6), P(>= 10) against independence.
Usage: .venv/bin/python3 -I india_validate.py data/india/geoBoundaries-IND-ADM1_simplified.geojson
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from india_adjacency import load, adjacency
from india_pool import families, pool, mps_count, centroids
from complexity import Pool, tw_solve, plan
from tn_mps import L_K, lam_K

path = sys.argv[1]; units = load(path); names = [u[0] for u in units]; n = len(units)
edges = list(adjacency(units).keys()); cen = centroids(path)
south = [k for k, nm in enumerate(names) if nm.split()[0] in ("Andhra", "Goa", "Karnātaka", "Kerala", "Mahārāshtra", "Puducherry", "Tamil", "Telangāna")]
print("southern sub-map:", ", ".join(names[k] for k in south))
idx = {k: i for i, k in enumerate(south)}
sub_edges = [(idx[a], idx[b]) for a, b in edges if a in idx and b in idx]
sub_order = list(np.argsort(cen[south][:, 0] - cen[south][:, 1]))
fam = families(len(south), sub_edges)
print("1. exact elimination vs compressed MPS (cutoff 1e-13), southern sub-map, caps of 4")
for name, kappa in (("pairs", 0.05), ("neighbourhood", 0.05), ("pairs+triples", 0.03)):
    sets = fam[name]; p = pool(len(south), sets, kappa)
    ex, info = tw_solve(p, "count", order="minfill"); mp, peak = mps_count(len(south), sets, kappa, sub_order)
    print(f"   {name:14s}: width {info['width']:4.1f} bits, MPS bond {peak:3d}; max |exact - MPS| = {np.max(np.abs(ex - mp)):.1e}; P(>=3) exact {ex[3:].sum():.6e}", flush=True)

fam = families(n, edges); order = list(np.argsort(cen[:, 0] - cen[:, 1]))
print("\n2. whole of India, neighbourhood shocks, exact elimination with the counter saturated at 3")
p = pool(n, fam["neighbourhood"], 0.05); t0 = time.perf_counter()
c3, info = tw_solve(p, "count", kcap=3, order="minfill")
print(f"   P(>=3 exhausted) exact = {c3[3]:.6e} (width {info['width']:.1f} bits, {time.perf_counter() - t0:.0f} s); MPS gave 1.524e-01", flush=True)

print("\n3. whole of India, compressed MPS, caps of 4: P(>= k exhausted)")
ind, _ = tw_solve(Pool([4] * n, [L_K] * n, [np.asarray(lam_K / L_K)] * n, [], 3.0), "count")
print(f"   {'independent':14s}: P(>=3) {ind[3:].sum():.4e}  P(>=6) {ind[6:].sum():.4e}  P(>=10) {ind[10:].sum():.4e}")
for name, kappa in (("pairs", 0.05), ("pairs+triples", 0.03)):
    full, peak = mps_count(n, fam[name], kappa, order)
    print(f"   {name:14s}: P(>=3) {full[3:].sum():.4e}  P(>=6) {full[6:].sum():.4e}  P(>=10) {full[10:].sum():.4e}  (bond {peak})", flush=True)

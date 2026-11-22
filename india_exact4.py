"""
India, caps of 4 quarter steps, all three shock families by EXACT elimination (review 5, 14 Nov 2026).

Before, the two border families at caps of 4 (largest min-fill tables 2^25.5 and 2^51) used the compressed MPS, whose deep
tail (P(>= 10 exhausted) ~ 1e-6) was not checked against an exact value.  Listing each unit's shocks in a better order
(chain_order.best_order) brings them to 16.3 and 23.2 bits, so here every family is exact: P(>= 3), P(>= 6) and P(>= 10
exhausted) with the counter saturated at 10, and the compressed-MPS values of india_pool.py for comparison.
Usage: .venv/bin/python3 -I india_exact4.py data/india/geoBoundaries-IND-ADM1_simplified.geojson > india_exact4.txt
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from india_adjacency import load, adjacency
from india_pool import families, pool, centroids, mps_count
from complexity import tw_solve, Pool
from chain_order import reorder
from tn_mps import L_K, lam_K
units = load(sys.argv[1]); n = len(units); edges = list(adjacency(units).keys()); fam = families(n, edges)
order = list(np.argsort(centroids(sys.argv[1])[:, 0] - centroids(sys.argv[1])[:, 1]))
ind, _ = tw_solve(Pool([4] * n, [L_K] * n, [np.asarray(lam_K / L_K)] * n, [], 3.0), "count", kcap=10)
print(f"India, {n} units, caps of 4 quarter steps, three-year term; exact elimination (min-fill, shocks reordered), counter saturated at 10")
print(f"{'family':>14s} {'shocks':>6s} | {'width':>6s} {'search':>7s} {'time':>7s} | {'P(>=3)':>11s} {'P(>=6)':>11s} {'P(>=10)':>11s} {'x indep.':>8s} | "
      f"{'MPS P(>=3)':>11s} {'MPS P(>=6)':>11s} {'MPS P(>=10)':>11s} {'MPS rel. err. at 10':>19s}")
print(f"{'independent':>14s} {0:6d} | {'':>23s} | {ind[3:].sum():11.4e} {ind[6:].sum():11.4e} {ind[10]:11.4e} {1:8.1f} |")
for name, kappa in (("pairs", 0.05), ("pairs+triples", 0.03), ("neighbourhood", 0.05)):
    p = pool(n, fam[name], kappa); t0 = time.process_time(); reorder(p, tries=60); ts = time.process_time() - t0
    t0 = time.process_time(); c, info = tw_solve(p, "count", kcap=10, order="minfill"); te = time.process_time() - t0
    row = (f"{name:>14s} {len(fam[name]):6d} | {info['width']:6.1f} {ts:6.1f}s {te:6.1f}s | {c[3:].sum():11.4e} {c[6:].sum():11.4e} {c[10]:11.4e} "
           f"{c[10] / ind[10]:8.1f} |")
    if name != "neighbourhood":
        full, peak = mps_count(n, fam[name], kappa, order); m10 = full[10:].sum()
        row += f" {full[3:].sum():11.4e} {full[6:].sum():11.4e} {m10:11.4e} {abs(m10 / c[10] - 1):19.1e}"
    print(row, flush=True)

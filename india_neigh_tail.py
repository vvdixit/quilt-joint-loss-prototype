"""India neighbourhood shock family, caps of 4 quarter steps: P(>= 6) and P(>= 10 exhausted) by exact elimination
(min-fill order) with the counter saturated at 10 (Section 4.3 table).
Usage: .venv/bin/python3 -I india_neigh_tail.py data/india/geoBoundaries-IND-ADM1_simplified.geojson"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from india_adjacency import load, adjacency
from india_pool import families, pool
from complexity import tw_solve
units = load(sys.argv[1]); n = len(units); edges = list(adjacency(units).keys())
p = pool(n, families(n, edges)["neighbourhood"], 0.05); t0 = time.perf_counter()
c, info = tw_solve(p, "count", kcap=10, order="minfill")
print(f"neighbourhood, caps 4: P(>=3) {c[3:].sum():.6e}  P(>=6) {c[6:].sum():.6e}  P(>=10) {c[10]:.6e}  "
      f"(width {info['width']:.1f} bits, {time.perf_counter() - t0:.0f} s)")

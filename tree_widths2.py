"""Table 1 tree column for the benchmark cells (15 Nov 2026): tree-combination width (TreePool, count leaves) vs best
chain width, median over the ten bench3 pools of each cell. Run: python3 tree_widths2.py > tree_widths2.txt"""
import json, glob, os
import numpy as np
from tree_combine import TreePool
from allocation_benchmark2 import make
HERE = os.path.dirname(os.path.abspath(__file__)); cells = {}
for f in sorted(glob.glob(os.path.join(HERE, "bench3", "*_*_*_*.json"))):
    r = json.load(open(f)); k = (r["geometry"], r["strength"], r["size"])
    if k[0] == "grid" and k[2] == "7x7": continue
    t = TreePool(make(*k, r["seed"]), leaves="count").width()
    cells.setdefault(k, []).append((t, r.get("width_chain", np.nan), r["width"]))
for k, v in sorted(cells.items()):
    v = np.array(v); print(f"{' '.join(k):24s} pools {len(v):2d}: tree {np.median(v[:,0]):5.1f}  best chain {np.nanmedian(v[:,1]):5.1f}  used {np.median(v[:,2]):5.1f}", flush=True)

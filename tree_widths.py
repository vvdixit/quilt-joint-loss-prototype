"""Widths for Table 1 (review 6): tree combination (tree_combine.TreePool) on the 7x7 grid (5 pools), India bordering pairs (benchmark rates) and the India caps-4 families. Run: python3 -I tree_widths.py data/india/geoBoundaries-IND-ADM1_simplified.geojson > tree_widths.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tree_combine import TreePool
from chain_order import width
from allocation_benchmark2 import make
for seed in range(1, 6):
    p = make("grid", "strong", "7x7", seed)
    print("grid 7x7 seed", seed, "tree count %.1f piece %.1f" % (TreePool(p, leaves="count").width(), TreePool(p, leaves="piece").width()), flush=True)
p = make("india", "weak", "36", 1)
print("india pairs bench", "tree count %.1f piece %.1f" % (TreePool(p, leaves="count").width(), TreePool(p, leaves="piece").width()), flush=True)
from india_adjacency import load, adjacency
from india_pool import families, pool
units = load(sys.argv[1]); n = len(units); edges = list(adjacency(units).keys()); fam = families(n, edges)
for name, kappa in (("pairs", 0.05), ("pairs+triples", 0.03), ("neighbourhood", 0.05)):
    q = pool(n, fam[name], kappa)
    print("india caps4", name, "tree count %.1f piece %.1f" % (TreePool(q, leaves="count").width(), TreePool(q, leaves="piece").width()), flush=True)

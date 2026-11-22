"""Exact pass on the India 36-unit event-loss table (india_elt.npz from india_event_set.py): widths with shocks as listed and
with the best chain order, then the loss distribution, VaR/TVaR and every unit's allocation.
Run: python3 india_event_exact.py > india_event_exact.txt"""
import sys, os, time, math
import numpy as np
from event_set import pools, CAP
from chain_order import best_order
from complexity import tw_alloc
from hetero_benchmark import tail_measures
d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "india_elt.npz")); vecs, rates, names = d["vecs"], d["rates"], list(d["names"])
A, B, C = pools(vecs, rates)
cpu = time.process_time
for nm, P in (("A exact event set", A), ("B footprint groups", B)):
    c = cpu(); sh, w = best_order(P, tries=20, random_above=24); ts = cpu() - c
    print(f"{nm}: {len(P.shocks)} shock types; width as listed {w['as built']:.1f}, by position {w['by position']:.1f}, region min-fill {w['region min-fill']:.1f}, "
          f"best {min(w.values()):.1f} bits ({min(w, key=w.get)}); search {ts:.1f} s", flush=True)
    P.shocks = sh
    if min(w.values()) <= 27:
        c = cpu(); p, wt, info = tw_alloc(P, order="minfill", chunk="auto"); te = cpu() - c
        v, tv, Al = tail_measures(p, wt); o = np.argsort(-Al)
        print(f"  exact pass {te:.1f} s (width {info['width']:.1f}); VaR {v * STEP if False else v * 17.5:.0f}m, TVaR {tv * 17.5:.1f}m, "
              f"sum of allocations {Al.sum() * 17.5:.1f}m; largest: " + ", ".join(f"{names[i]} {Al[i] * 17.5:.1f}" for i in o[:8]), flush=True)
        np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"india_exact_{nm[0]}.npy"), np.concatenate([[v, tv], Al]))

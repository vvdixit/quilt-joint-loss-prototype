"""width of the India ELT at higher proxy triggers (sensitivity); run after india_event_set.py ... t1 for each t1."""
import sys, glob, numpy as np
from event_set import pools
from chain_order import best_order
for f in sorted(glob.glob("india_elt_t*.npz")) + ["india_elt.npz"]:
    d = np.load(f); vecs, rates = d["vecs"], d["rates"]; sz = (vecs > 0).sum(1)
    A, B, C = pools(vecs, rates); sh, w = best_order(A, tries=5, random_above=40)
    loc = sz <= 2; A2, _, _ = pools(vecs[loc], rates[loc]); sh2, w2 = best_order(A2, tries=0, random_above=99)
    print(f"{f}: t1 {float(d['t1']):.2f}; {len(vecs)} vectors, paying events {rates.sum():.3f}/yr, largest footprint {sz.max()}, wide (>=3) rate {rates[sz >= 3].sum():.4f}/yr; "
          f"width full {min(w.values()):.1f} bits, local part {min(w2.values()):.1f}", flush=True)

"""Widths for the US coastal-county ELT (Table 4): the 3-copy subset (us_elt_b3.npz, 228 years) with all footprints and with
footprints capped at 20 / 10 / 5 counties; min-fill width with the three standard chain orders.  Subsets of shock types
cannot need wider elimination than... (treewidth is monotone under subgraphs; min-fill is a heuristic, so these are
heuristic widths).  Also log2 of the full state lattice 3^n.  Run: python3 us_width.py > us_width.txt"""
import time, math, numpy as np
from event_model import EventPool
from chain_order import best_order
CAP = 2
for f in ("us_elt_b3.npz",):
    d = np.load(f); vecs, rates = d["vecs"], d["rates"]; n = vecs.shape[1]
    own = np.zeros(n); ol = np.zeros((n, CAP)); sh = []
    for v, r in zip(vecs, rates):
        S = list(np.nonzero(v)[0])
        if len(S) == 1: own[S[0]] += r; ol[S[0], v[S[0]] - 1] += r
        else: sh.append(dict(S=S, mu=float(r), sev={i: np.eye(CAP)[v[i] - 1] for i in S}))
    law = [w / w.sum() if w.sum() > 0 else np.eye(CAP)[0] for w in ol]
    print(f"{f}: {n} counties, {len(vecs)} vectors; full lattice log2(3^n) = {n * math.log2(3):.1f} bits", flush=True)
    for m in (10 ** 6, 20, 10, 5):
        keep = [s for s in sh if len(s["S"]) <= m]; A = EventPool([CAP] * n, list(own), law, keep, t=1.0); t = time.process_time()
        _, w = best_order(A, tries=0, random_above=999)
        print(f"  footprints <= {m if m < 10 ** 6 else 'all'}: {len(keep)} multi-county vectors, rate {sum(s['mu'] for s in keep):.3f}/yr; width {min(w.values()):.1f} bits ({time.process_time() - t:.1f} s)", flush=True)

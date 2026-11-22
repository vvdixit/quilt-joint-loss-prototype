"""Paper I, Section 4.8: exact elimination of the six-country event set (model A, one shock type per distinct country
step vector), for comparison with the sparse 15,625-state generator that event_set.py now uses for model A.
Run:  python3 -I event_set_elim.py data/usgs/usgs_centralasia_M5_1973_2025.csv   (the catalogue is untrusted data)"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from usgs_fit import load, smax, steps, annual
from event_set import Catalogue, pools, summary, p_exhausted, STEP

ev = load(sys.argv[1])
t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(smax(ev), t))[:, [3, 4]].astype(bool).mean() - 0.039))
cat = Catalogue(ev); vecs, rates = cat.elt(t1); A = pools(vecs, rates)[0]
r = summary(A); t0 = time.process_time(); p2 = p_exhausted(A, 2); t2 = time.process_time() - t0
print(f"model A by exact elimination (min-fill): {len(A.shocks)} shock types, width {r['width']:.1f} bits, {r['time']:.2f} s CPU for the loss "
      f"distribution and every allocation (+{t2:.2f} s for P(>=2 exhausted)) | VaR {r['v'] * STEP:.0f}m, TVaR {r['tv'] * STEP:.1f}m, "
      f"P(>=2 exhausted) {p2:.2e} | allocations " + ", ".join(f"{a * STEP:.1f}" for a in r["A"]))

"""Paper I, Section 4.8: the same event set with payouts per exposure city (37 cities) instead of per country; min-fill
dry run of the largest elimination table.  Run: python3 -I event_city.py data/usgs/usgs_centralasia_M5_1973_2025.csv"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from usgs_fit import load, smax, steps, annual
from event_set import Catalogue, shaking, gr_mag, CITY
from event_model import EventPool, plan_event
ev = load(sys.argv[1]); t1 = 4.95; cat = Catalogue(ev)
M = gr_mag(cat.u, cat.b); idx = np.nonzero(M >= t1)[0]; parts = []
for s0 in range(0, idx.size, 200000):
    j = idx[s0:s0 + 200000]; Kc = steps(shaking(cat.lat[j], cat.lon[j], cat.dep[j], M[j]), t1); parts.append(Kc[Kc.sum(1) > 0])
K = np.concatenate(parts)
print(f"stochastic catalogue {cat.years} years")
vecs, counts = np.unique(K, axis=0, return_counts=True); rates = counts / cat.years
multi = (vecs > 0).sum(1) > 1; fps = {tuple(np.nonzero(v)[0]) for v in vecs[multi]}
print(f"city level: {len(vecs)} distinct vectors, {multi.sum()} multi-city, {len(fps)} footprints; paying events {rates.sum():.3f}/yr; max cities per event {(vecs>0).sum(1).max()}")
n = vecs.shape[1]; own = np.zeros(n); law = np.zeros((n, 4)); sh = []
for v, r in zip(vecs, rates):
    S = np.nonzero(v)[0]
    if len(S) == 1: own[S[0]] += r; law[S[0], v[S[0]] - 1] += r
    else: sh.append(dict(S=list(S), mu=r, sev={i: np.eye(4)[v[i] - 1] for i in S}))
sev = [law[i] / law[i].sum() if law[i].sum() else np.eye(4)[0] for i in range(n)]
A = EventPool([4] * n, list(own), sev, sh, t=3.0)
t0 = time.time(); e = plan_event(A); print(f"exact event set, min-fill: largest table 2^{math.log2(e):.1f} ({time.time()-t0:.1f} s planning)")
groups = {}
for s in sh: groups.setdefault(tuple(s["S"]), 0.0); groups[tuple(s["S"])] += s["mu"]
B = EventPool([4] * n, list(own), sev, [dict(S=list(S), mu=r) for S, r in groups.items()], t=3.0)
print(f"footprint groups ({len(groups)}): largest table 2^{math.log2(plan_event(B)):.1f}")

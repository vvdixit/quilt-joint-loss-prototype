"""How accurate are regional TVaR allocations at the simulation sizes used in practice? (16 Nov 2026)
Plain simulation of the 220 bench3 pools (three-year terms): per-region relative RMSE from the saved replications at 1e5
terms, scaled as 1/sqrt(N) to N = 10,000 / 50,000 / 100,000 / 1,000,000 simulated terms (RMSE ~ N^-1/2 for this estimator;
checked against the 1e5-term replications only).  Reported per cell (median over the ten pools): the median region's and the
worst region's relative RMSE, the share of regions with relative RMSE above 5% and above 10%, and the pool TVaR's relative
RMSE.  Also the share of regions whose allocation the simulation misorders against its neighbour in size by more than the
gap between them (rank instability), estimated as P(|error| > half the gap to the next-larger share).
Run: python3 practice_error.py > practice_error.txt"""
import json, glob, numpy as np
from math import erf, sqrt
Ns = (10_000, 50_000, 100_000, 1_000_000)
cells = {}
for f in sorted(glob.glob("bench3/*_*_*_*.json")):
    r = json.load(open(f)); m = r["mc"]["plain"]; A = np.abs(np.array(r["A"])); rm = np.array(m["rmse"]); N0 = m["N"]
    rel = rm / A; tv = m["tvar_rmse"] / r["tvar"]
    o = np.argsort(A); gaps = np.diff(A[o]); sd = rm[o][:-1]
    out = {}
    for N in Ns:
        s = np.sqrt(N0 / N); rr = rel * s
        pmis = np.array([1 - erf((g / 2) / (sqrt(2) * d * s)) for g, d in zip(gaps, sd)]) if len(gaps) else np.array([0.0])
        out[N] = (np.median(rr), rr.max(), (rr > 0.05).mean(), (rr > 0.10).mean(), tv * s, pmis.mean())
    cells.setdefault((r["geometry"], r["strength"], r["n"]), []).append(out)
print("plain simulation, three-year terms; per cell: median over ten pools of [median region rel. RMSE | worst region | share of regions > 5% | > 10% | pool TVaR rel. RMSE | mean P(adjacent shares misordered)]")
o = {"coast": 0, "coast4": 1, "grid": 2, "india": 3}
for N in Ns:
    print(f"\nN = {N:,} terms")
    for k in sorted(cells, key=lambda k: (o[k[0]], k[1], k[2])):
        v = np.array([x[N] for x in cells[k]]); med = np.median(v, 0)
        print(f"  {k[0]:6s} {k[1]:6s} {k[2]:4d}: median {med[0]:6.1%} | worst {med[1]:6.1%} | >5% {med[2]:5.0%} | >10% {med[3]:5.0%} | TVaR {med[4]:6.2%} | misorder {med[5]:5.0%}")
allv = {N: np.array([x[N] for c in cells.values() for x in c]) for N in Ns}
for N in Ns:
    v = allv[N]
    print(f"ALL 220 pools, N = {N:,}: median-region rel. RMSE median {np.median(v[:, 0]):.1%} [10-90%: {np.quantile(v[:, 0], .1):.1%}, {np.quantile(v[:, 0], .9):.1%}]; "
          f"worst region median {np.median(v[:, 1]):.1%} [{np.quantile(v[:, 1], .1):.1%}, {np.quantile(v[:, 1], .9):.1%}]; regions > 5%: median {np.median(v[:, 2]):.0%}; "
          f"> 10%: {np.median(v[:, 3]):.0%}; pool TVaR {np.median(v[:, 4]):.2%}")

"""
Break-even law (15 Nov 2026), checked on the 220 bench3 pools.
Exact pass (without the order search): time T_e = c_e P E, with E = the states its tables hold in total (dry-run count of
table entries over the whole elimination) and P = generating-function points.  Plain simulation of every share to
relative RMSE delta: T_s = c_s n V / delta^2, V = the worst share's per-draw relative variance, n = regions.  Equal times:
     delta* = kappa sqrt(n V / (P E)),   kappa = sqrt(c_s / c_e).
Per pool: delta*_plain = 0.01 sqrt(T_s(1%) / T_e) (no USD floor), V, E, P from the saved records.  Reported: the fit of
log delta* on log sqrt(nV/(PE)) (the law says slope 1), kappa's spread, and how often one median kappa predicts delta* within
a factor 2.  Run: python3 breakeven_law.py > breakeven_law.txt
"""
import json, glob, numpy as np
rows = []
for f in sorted(glob.glob("bench3/*_*_*_*.json")):
    r = json.load(open(f))
    if "work" not in r: continue
    A = np.abs(np.array(r["A"])); m = r["mc"]["plain"]; rel = np.array(m["rmse"]) / A
    V = float((rel ** 2 * m["N"]).max()); Ts = m["cpu_quiet"] * (rel.max() / 0.01) ** 2; Te = r["exact_cpu_quiet"] - r["search_cpu"]
    E, P = r["work"]["entries"], r["work"]["points"]
    rows.append(dict(cell=f"{r['geometry']} {r['strength']} {r['n']}", geo=r["geometry"], n=r["n"], V=V, E=E, P=P, d=0.01 * np.sqrt(Ts / Te),
                     cs=m["cpu_quiet"] / (m["N"] * r["n"]), ce=Te / (P * E)))
x = np.log([np.sqrt(q["n"] * q["V"] / (q["P"] * q["E"])) for q in rows]); y = np.log([q["d"] for q in rows])
sl, ic = np.polyfit(x, y, 1); cor = np.corrcoef(x, y)[0, 1]; k = np.exp(y - x); km = np.median(k)
print(f"{len(rows)} pools: fit log delta*_plain = {sl:.2f} log sqrt(nV/(PE)) {ic:+.2f} (law: slope 1); correlation {cor:.3f}")
print(f"kappa = delta* / sqrt(nV/(PE)): median {km:.2f}, 10-90% [{np.quantile(k, .1):.2f}, {np.quantile(k, .9):.2f}]; one median kappa predicts delta* "
      f"within a factor 2 in {np.mean(np.abs(np.log(k / km)) < np.log(2)):.0%} of pools, within 1.5 in {np.mean(np.abs(np.log(k / km)) < np.log(1.5)):.0%}")
cs = np.array([q["cs"] for q in rows]); ce = np.array([q["ce"] for q in rows])
print(f"per-unit costs: simulation {np.median(cs):.2e} s per draw per region (10-90% {np.quantile(cs, .1):.2e}-{np.quantile(cs, .9):.2e}); "
      f"exact {np.median(ce):.2e} s per state per point (10-90% {np.quantile(ce, .1):.2e}-{np.quantile(ce, .9):.2e})")
for g in ("coast", "coast4", "grid", "india"):
    kk = [kq for q, kq in zip(rows, k) if q["geo"] == g]; print(f"  kappa, {g}: median {np.median(kk):.2f} [{min(kk):.2f}, {max(kk):.2f}]")
json.dump([dict(cell=q["cell"], geo=q["geo"], pred=float(km * np.sqrt(q["n"] * q["V"] / (q["P"] * q["E"]))), meas=float(q["d"])) for q in rows], open("breakeven_law.json", "w"))

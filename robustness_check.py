"""
Robustness of the Section 4.2 every-share ratio (sim/exact at 1%) to the benchmark's choices (15 Nov 2026, referee).
From the saved bench3/*.json and the per-pass log bench3/time4.txt only; no new runs.
 main      : as Table 2 (minimum over timing passes for both methods; best of four estimators per pool, after the fact)
 one pass  : both methods from timing pass 4 alone (back to back, identical conditions; CE tilt fit from the json)
 CE only / strat only : one fixed estimator for every pool (no choice after the fact)
 p90 share : 90th-percentile region instead of the worst (target max(1% x share, USD 0.1m))
 no floor  : every share to 1% relative, no USD 0.1m floor
 floor-bound: share of regions whose target is set by the USD 0.1m floor at 1%
Usage: python3 robustness_check.py > robustness_check.txt
"""
import json, glob, os, re
import numpy as np
from allocation_benchmark3_summary import FLOOR, UNIT
HERE = os.path.dirname(os.path.abspath(__file__)); TAU = 0.01
log = {}
for line in open(os.path.join(HERE, "bench3", "time4.txt")):
    m = re.match(r"(\S+\.json): exact ([\d.]+) s .*?; plain ([\d.]+) s/run; strat ([\d.]+) s/run; is2 ([\d.]+) s/run; ce ([\d.]+) s/run", line)
    if m: log[m.group(1)] = dict(exact=float(m.group(2)), plain=float(m.group(3)), strat=float(m.group(4)), is2=float(m.group(5)), ce=float(m.group(6)))
def t_est(rec, m, cpu, agg="max", floor=True):
    A = np.abs(np.array(rec["A"])); rmse = np.array(m["rmse"])
    x = rmse / (np.maximum(TAU * A, FLOOR / UNIT) if floor else TAU * A)
    x = x.max() if agg == "max" else np.quantile(x, 0.9)
    return m.get("pilot_cpu_quiet", 0.0) + cpu * x ** 2
def ratios(rec, f):
    ex = rec["exact_cpu_quiet"]; mc = rec["mc"]; out = {}
    out["main"] = min(t_est(rec, m, m["cpu_quiet"]) for m in mc.values()) / ex
    if f in log:
        L = log[f]; out["one pass"] = min(t_est(rec, mc[k], L[k]) for k in mc) / L["exact"]
    out["CE only"] = t_est(rec, mc["ce"], mc["ce"]["cpu_quiet"]) / ex
    out["strat only"] = t_est(rec, mc["strat"], mc["strat"]["cpu_quiet"]) / ex
    out["p90 share"] = min(t_est(rec, m, m["cpu_quiet"], agg="p90") for m in mc.values()) / ex
    out["no floor"] = min(t_est(rec, m, m["cpu_quiet"], floor=False) for m in mc.values()) / ex
    A = np.abs(np.array(rec["A"])); out["floor-bound"] = float((TAU * A < FLOOR / UNIT).mean())
    return out
cells = {}
for f in glob.glob(os.path.join(HERE, "bench3", "*_*_*_*.json")):
    r = json.load(open(f))
    if "exact_cpu_quiet" in r: cells.setdefault((r["geometry"], r["strength"], r["n"]), []).append(ratios(r, os.path.basename(f)))
keys = ["main", "one pass", "CE only", "strat only", "p90 share", "no floor", "floor-bound"]
print("every share at 1%: median over the ten pools of simulation time / exact time (above 1: exact faster); last column: fraction of regions bound by the USD 0.1m floor")
print(f"{'cell':22s} " + " ".join(f"{k:>11s}" for k in keys))
o = {"coast": 0, "coast4": 1, "grid": 2, "india": 3}
for k in sorted(cells, key=lambda k: (o[k[0]], k[1] == "weak", k[2])):
    rs = cells[k]; print(f"{k[0]+' '+k[1]+' '+str(k[2]):22s} " + " ".join(f"{np.median([r[c] for r in rs if c in r]):11.2f}" for c in keys))

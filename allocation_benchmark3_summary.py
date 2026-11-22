"""
Tables for Section 4.2 from bench3/*.json (allocation_benchmark3.py, ten pools per cell).

Simulation time for a target = pilot + (CPU per run) x (RMSE / tolerance)^2, from R replications; best simulation = the
fastest of plain, strat, is2, ce for that target and pool, chosen after the fact (favours simulation).  Targets:
 tvar    pool TVaR99.5 to tau/10 relative RMSE
 median  the median region's allocation to tau relative RMSE
 all     every region's allocation within max(tau x its share, USD 0.1m) RMSE
with tau = 1% in the main table.  Exact time = order search + planning + one forward-backward pass (quiet CPU, best of
three).  Ratio = simulation / exact (above 1: exact faster).  Per cell: median over pools, interquartile range, range,
number of pools in which the exact pass is faster, and a 95% bootstrap interval for the median ratio (4,000 resamples).
Break-even tolerance (for tvar: the TVaR tolerance itself): the tau at which best simulation and the exact pass take the same time (below it exact is faster).
Second table: time against tolerance, tau from 0.1% to 10% (median over pools), for the figure.
Usage: python3 allocation_benchmark3_summary.py > allocation_benchmark3.txt     (--json also writes bench3/summary.json)
"""
import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FLOOR, UNIT = 0.1, 10.0
TAUS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
NAME = {"coast": "coast (2-3)", "coast4": "coast (2-4)", "grid": "grid", "india": "India"}

def sim_time(rec, tgt, tau):
    A = np.abs(np.array(rec["A"])); best = np.inf
    for m in rec["mc"].values():
        rmse = np.array(m["rmse"]); c = m["cpu_quiet"]; base = m.get("pilot_cpu_quiet", 0.0)
        x = (m["tvar_rmse"] / (tau / 10 * rec["tvar"]) if tgt == "tvar" else np.median(rmse / A) / tau if tgt == "median"
             else (rmse / np.maximum(tau * A, FLOOR / UNIT)).max())
        best = min(best, base + c * max(x, 0.0) ** 2)
    return best

def breakeven(rec, tgt, ex=None):
    """the tolerance tau at which best simulation takes as long as the exact pass; nan if simulation is faster at every
    tolerance (for 'all' the USD 0.1m floor can bind, so simulation time stops growing).  For 'tvar' the returned value is
    the TVaR tolerance itself (tau / 10)."""
    ex = rec["exact_cpu_quiet"] if ex is None else ex; lo, hi = 1e-5, 1.0
    if sim_time(rec, tgt, lo) < ex: return np.nan
    if sim_time(rec, tgt, hi) > ex: return np.inf
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if sim_time(rec, tgt, mid) > ex: lo = mid
        else: hi = mid
    return lo / 10 if tgt == "tvar" else lo

def boot(x, B=4000, seed=1):
    rng = np.random.default_rng(seed); x = np.asarray(x); m = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return np.quantile(m, [0.025, 0.975])

if __name__ == "__main__":
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "bench3", "*_*_*_*.json")))]
    recs = [r for r in recs if "exact_cpu_quiet" in r]; cells = {}
    for r in recs: cells.setdefault((r["geometry"], r["strength"], r["n"]), []).append(r)
    order = sorted(cells, key=lambda k: ({"coast": 0, "coast4": 1, "grid": 2, "india": 3}[k[0]], k[1] != "weak", k[2])); out = []
    q = lambda x, p: float(np.quantile(x, p))
    print("Section 4.2 benchmark, ten pools per cell (allocation_benchmark3.py). CPU seconds, one core, both methods timed one pool at a "
          "time.\nratio = best simulation / exact (above 1: exact faster); median [interquartile range] (min-max); n> = pools with exact "
          "faster; CI = 95% bootstrap interval of the median ratio\n")
    hdr = (f"{'pool':12s} {'dep.':6s} {'n':>4s} {'pools':>5s} {'share':>5s} {'bits':>5s} {'built':>5s} {'exact s':>18s} {'search':>6s} | {'target':6s} "
           f"{'sim s':>8s} {'ratio':>7s} {'[IQR]':>15s} {'(range)':>15s} {'n>':>5s} {'CI':>14s} {'break-even tau':>20s}")
    print(hdr); print("-" * len(hdr))
    for k in order:
        rs = cells[k]; ex = np.array([r["exact_cpu_quiet"] for r in rs]); row = dict(geometry=k[0], strength=k[1], n=k[2], pools=len(rs),
            share=float(np.median([r["share"] for r in rs])), width=float(np.median([r["width"] for r in rs])),
            width_built=float(np.median([r["width_built"] for r in rs])), exact=[q(ex, .5), q(ex, .25), q(ex, .75)],
            search=float(np.median([r["search_cpu"] for r in rs])), targets={}, curve={})
        for j, tgt in enumerate(("tvar", "median", "all")):
            st = np.array([sim_time(r, tgt, 0.01) for r in rs]); rat = st / ex; be = np.array([breakeven(r, tgt) for r in rs]); ci = boot(rat)
            pas = np.array([r["exact_cpu_quiet"] - r["search_cpu"] for r in rs]); rat_p = st / pas
            nb = int(np.isnan(be).sum()); be = np.where(np.isnan(be), 0.0, be)
            row["targets"][tgt] = dict(sim=q(st, .5), ratio=q(rat, .5), iqr=[q(rat, .25), q(rat, .75)], range=[float(rat.min()), float(rat.max())],
                                       faster=int((rat > 1).sum()), ci=ci.tolist(), breakeven=[q(be, .5), q(be, .25), q(be, .75)],
                                       never=nb, ratio_pass=q(rat_p, .5), faster_pass=int((rat_p > 1).sum()))
            lead = (f"{NAME[k[0]]:12s} {k[1]:6s} {k[2]:4d} {len(rs):5d} {row['share']:5.0%} {row['width']:5.1f} {row['width_built']:5.1f} "
                    f"{q(ex, .5):7.2f} [{q(ex, .25):.2f},{q(ex, .75):.2f}] {row['search']:6.2f}" if j == 0 else " " * 73)
            f3 = lambda x: f"{x:.3f}" if x < 0.1 else f"{x:.2f}"
            print(f"{lead:73s} | {tgt:6s} {q(st, .5):8.2f} {f3(q(rat, .5)):>7s} [{f3(q(rat, .25))}, {f3(q(rat, .75))}] ({f3(rat.min())}-{f3(rat.max())}) "
                  f"{int((rat > 1).sum()):2d}/{len(rs):<2d} [{f3(ci[0])}, {f3(ci[1])}]  {q(be, .5):.2%} [{q(be, .25):.2%}, {q(be, .75):.2%}]"
                  + (f" (sim. faster at every tol. in {nb})" if nb else "") + f" | pass only: {f3(q(rat_p, .5))}, {int((rat_p > 1).sum())}/{len(rs)}")
            row["curve"][tgt] = [float(np.median([sim_time(r, tgt, t) for r in rs])) for t in TAUS]
        out.append(row); print()
    print("\nTime against tolerance: median over pools of the best simulation time (s) for every share within max(tau x share, USD 0.1m); "
          "exact = one pass at any tolerance")
    print(f"{'pool':12s} {'dep.':6s} {'n':>4s} {'exact':>8s} | " + " ".join(f"{t:>8.1%}" for t in TAUS))
    for row in out:
        print(f"{NAME[row['geometry']]:12s} {row['strength']:6s} {row['n']:4d} {row['exact'][0]:8.2f} | " + " ".join(f"{x:8.2f}" for x in row["curve"]["all"]))
    print("\nOrder of each region's shocks chosen by the search (pools): " + ", ".join(
        f"{k}: {v}" for k, v in sorted({o: sum(1 for r in recs if r["order"].split()[0] == o) for o in {r["order"].split()[0] for r in recs}}.items())))
    if "--json" in sys.argv: json.dump(dict(taus=TAUS, cells=out), open(os.path.join(HERE, "bench3", "summary.json"), "w"), indent=1)

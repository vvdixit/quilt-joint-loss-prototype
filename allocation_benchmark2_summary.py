"""
Tables for Section 4.2 from the raw results of allocation_benchmark2.py (bench2/*.json).

Per pool, the time a Monte Carlo method needs for a target is (CPU time per run) x (RMSE / tolerance)^2 (+ the
cross-entropy pilot), from its R replications at N draws.  Targets:
 tvar    pool TVaR99.5 to 0.1% relative RMSE
 median  the median region's allocation to 1% relative RMSE
 all     every region's allocation within max(1% of its share, USD 0.1m) RMSE (the worst region decides; with R
         replications the worst of n noisy RMSE estimates is biased upward, which favours the exact pass)
 p90     90% of regions within max(1% of share, USD 0.1m)
Best simulation = the fastest of plain, strat, is2 and ce for that target, chosen after the fact (favours simulation).
Ratio = best simulation time / exact time (above 1: exact faster).  Cells report the median over pools and the range.
Times: quiet CPU times (allocation_benchmark2_quiet.py: one pool at a time, nothing else running, best of three) for both
methods where recorded; the main run's times were slowed about 1.75x by running three pools at once (review 4).
Usage: python3 allocation_benchmark2_summary.py [floor_usd_m] [--paper]  -> prints the tables (saved as allocation_benchmark2.txt);
--paper prints the compact markdown table of Section 4.2.
"""
import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); _args = [a for a in sys.argv[1:] if not a.startswith("--")]
FLOOR = float(_args[0]) if _args else 0.1
UNIT = 10.0                                                     # USD m per loss unit

def exact_time(r):
    return r.get("exact_cpu_quiet", r.get("exact_cpu_auto", r.get("exact_cpu", r["exact_time"])))

def times(rec):
    A = np.abs(np.array(rec["A"])); tol_all = np.maximum(0.01 * A, FLOOR / UNIT); out = {}
    for name, m in rec["mc"].items():
        rmse = np.array(m["rmse"]); c = m.get("cpu_quiet", m.get("cpu", m["dt"]))
        base = m.get("pilot_cpu_quiet", m.get("pilot_cpu", m.get("pilot", 0.0)))
        ratio_all = rmse / tol_all
        out[name] = dict(tvar=base + c * (m["tvar_rmse"] / (0.001 * rec["tvar"])) ** 2,
                         median=base + c * (np.median(rmse / A) / 0.01) ** 2,
                         all=base + c * ratio_all.max() ** 2, p90=base + c * np.quantile(ratio_all, 0.9) ** 2)
    return out

def main():
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "bench2", "*.json")))]
    cells = {}
    for r in recs: cells.setdefault((r["geometry"], r["strength"], r["n"], r["size"]), []).append(r)
    order = sorted(cells, key=lambda k: ({"coast": 0, "coast4": 1, "grid": 2, "india": 3}[k[0]], k[1], k[2]))
    print(f"Section 4.2 benchmark (allocation_benchmark2.py), CPU seconds, one core; USD floor {FLOOR}m per region; "
          f"cells = median over pools [range of the ratio]\n")
    hdr = (f"{'geometry':6s} {'dep.':6s} {'n':>4s} {'pools':>5s} {'width':>6s} {'exact':>8s} | {'target':6s} {'best sim.':>9s} "
           f"{'method':6s} {'sim/exact':>9s} {'[range]':>15s}")
    print(hdr); print("-" * len(hdr))
    for k in order:
        rs = cells[k]; ex = [exact_time(r) for r in rs]; T = [times(r) for r in rs]
        for j, tgt in enumerate(("tvar", "median", "p90", "all")):
            best = [min(t, key=lambda m: t[m][tgt]) for t in T]; bt = [t[b][tgt] for t, b in zip(T, best)]
            rat = [b / e for b, e in zip(bt, ex)]; meth = max(set(best), key=best.count)
            lead = (f"{k[0]:6s} {k[1]:6s} {k[2]:4d} {len(rs):5d} {np.median([r['width'] for r in rs]):6.1f} {np.median(ex):8.2f}" if j == 0
                    else " " * 40)
            print(f"{lead} | {tgt:6s} {np.median(bt):9.2f} {meth:6s} {np.median(rat):9.2f} [{min(rat):6.2f}, {max(rat):6.2f}]")
        print()
    print("Best simulation by method (counts over pools and targets):")
    cnt = {}
    for r in recs:
        t = times(r)
        for tgt in ("tvar", "median", "p90", "all"):
            b = min(t, key=lambda m: t[m][tgt]); cnt[b] = cnt.get(b, 0) + 1
    print("  " + ", ".join(f"{m}: {c}" for m, c in sorted(cnt.items())))
    print("\nWall-clock / CPU ratio of the exact pass (load check): " +
          ", ".join(f"{r['geometry'][0]}{r['n']}{r['strength'][0]}:{r['exact_time'] / r.get('exact_cpu', r['exact_time']):.2f}" for r in recs))

if __name__ == "__main__" and "--paper" not in sys.argv:
    main()

def paper_table():
    """compact markdown rows for the paper: medians over pools; ratio = best simulation / exact on every share (range)."""
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "bench2", "*.json")))]
    cells = {}
    for r in recs: cells.setdefault((r["geometry"], r["strength"], r["n"]), []).append(r)
    fmt = lambda x: f"{x:.2f} s" if x < 10 else f"{x:.0f} s"
    name = {"coast": "Coast", "coast4": "Coast, wider footprints", "grid": "Grid", "india": "India map"}
    print("| Pool | Regions | Shock share | Width (bits) | Exact pass | Simulation: TVaR to 0.1% | median share to 1% | "
          "every share to max(1%, USD 0.1m) | Simulation / exact, every share |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in sorted(cells, key=lambda k: ({"coast": 0, "coast4": 1, "grid": 2, "india": 3}[k[0]], k[1] != "weak", k[2])):
        rs = cells[k]; ex = [exact_time(r) for r in rs]; T = [times(r) for r in rs]
        best = lambda tgt: [min(t[m][tgt] for m in t) for t in T]
        rat = [b / e for b, e in zip(best("all"), ex)]
        rr = (f"{np.median(rat):.2f}" if np.median(rat) >= 0.05 else f"{np.median(rat):.3f}") + \
             (f" ({min(rat):.2f}–{max(rat):.2f})" if len(rs) > 1 and min(rat) >= 0.05 else "")
        side = f"{int(round(np.sqrt(k[2])))} × {int(round(np.sqrt(k[2])))}" if k[0] == "grid" else ""
        print(f"| {name[k[0]]}{' ' + side if side else ''} | {k[2]} | {np.median([r['share'] for r in rs]):.0%} | "
              f"{np.median([r['width'] for r in rs]):.1f} | {fmt(np.median(ex))} | {fmt(np.median(best('tvar')))} | "
              f"{fmt(np.median(best('median')))} | {fmt(np.median(best('all')))} | {rr} |")

if __name__ == "__main__" and "--paper" in sys.argv:
    paper_table()

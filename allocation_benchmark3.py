"""
Section 4.2 with ten pools per cell (review 5, 14 Nov 2026).  Same pools, methods and estimators as
allocation_benchmark2.py; ten seeds per cell instead of three, results in bench3/.

The exact pass lists each region's shocks in the best order found by chain_order.best_order (a dry-run search whose
CPU time is counted in the exact time); Monte Carlo does not depend on the listing.  Cells added here: the 7 x 7 grid,
the India map and the wider coast (footprints of 2 to 4 regions) with ten pools each.

Two passes, so that accuracy runs can share the machine but timings cannot:
 acc   exact allocation (one pass, min-fill, chunk="auto") and, per Monte Carlo method, R replications of N draws ->
       per-region RMSE.  Accuracy does not depend on load, so several workers may run at once.
 time  one pool at a time, one process: CPU time of the exact pass and of one run of each Monte Carlo method, best of
       three, both sides under the same conditions (as allocation_benchmark2_quiet.py).
Usage: python3 allocation_benchmark3.py acc geometry strength size seed [...]     (groups of four)
       python3 allocation_benchmark3.py time [again] [trees]     (again: one more pass over all pools, keeping the minimum;
                                                                    trees: the exact pass also tries tree-shaped combinations)
       with OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""
import sys, os, json, glob, time
import numpy as np
from complexity import tw_alloc
from hetero_benchmark import shock_share, tail_measures, mc_estimates
from mc_baselines import setup, estimate, ce_tilt
from allocation_benchmark2 import make, HERE
from chain_order import reorder, best_representation
TREES = "trees" in sys.argv                                    # also try tree-shaped combinations (tree_combine.py)
PILOT = "pilot" in sys.argv                                    # also run the method-selection pilot (method_select.py)

OUT = os.path.join(HERE, "bench3"); cpu = time.process_time

def acc(geometry, strength, size, seed0):
    seed = seed0
    for attempt in range(20):                                   # a draw whose shocks exceed some region's rate is skipped
        try:
            pool = make(geometry, strength, size, seed); break
        except AssertionError:
            seed += 1000
    tag = f"{geometry}_{strength}_{size}_{seed0}"; path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path): return
    px = make(geometry, strength, size, seed); reorder(px)      # same model, shocks listed in the best order found (chain_order.py)
    n = pool.n; p, w, info = tw_alloc(px, order="minfill", chunk="auto"); v, tv, A = tail_measures(p, w)
    rec = dict(geometry=geometry, strength=strength, size=size, seed=seed, n=n, shocks=len(pool.shocks), share=shock_share(pool),
               width=info["width"], var=int(v), tvar=float(tv), A=A.tolist(), mass_err=float(abs(p.sum() - 1)), mc={})
    R = 32 if n <= 100 else 24; st = setup(pool)
    def record(name, N, runs, extra=None):
        E = np.array([r[1] for r in runs]); et = np.array([r[0] for r in runs])
        rec["mc"][name] = dict(N=N, R=len(runs), rmse=np.sqrt(np.mean((E - A) ** 2, 0)).tolist(), bias=(E.mean(0) - A).tolist(),
                               tvar_rmse=float(np.sqrt(np.mean((et - tv) ** 2))), **(extra or {}))
    rng = np.random.default_rng(1000 + seed); record("plain", 10 ** 5, [mc_estimates(pool, 10 ** 5, rng)[1:3] for _ in range(R)])
    Nc = 10 ** 4
    def reps(rng, **kw):
        runs = []
        for _ in range(R):
            (pp, ww), _ = estimate(st, Nc, rng, **kw); vv, tt, AA = tail_measures(pp, ww); runs.append((tt, AA))
        return runs
    record("strat", Nc, reps(np.random.default_rng(23 + seed)))
    record("is2", Nc, reps(np.random.default_rng(23 + seed), kappa=2.0))
    rng = np.random.default_rng(57 + seed); mq = ce_tilt(st, 2000, rng)
    record("ce", Nc, reps(rng, tilt=mq), dict(tilt_median=float(np.median(mq / st["mus"]))))
    os.makedirs(OUT, exist_ok=True); json.dump(rec, open(path, "w"))
    rel = lambda m: np.median(np.array(rec["mc"][m]["rmse"]) / np.abs(A))
    print(f"{tag}: n={n}, {len(pool.shocks)} shocks, share {rec['share']:.0%}, width {info['width']:.1f} bits, TVaR {tv * 10:.1f}m; "
          + ", ".join(f"{m} {rel(m):.4f}" for m in rec["mc"]), flush=True)

def best(f, k=3, stop=60.0):
    ts = []
    for _ in range(k):
        c = cpu(); f(); ts.append(cpu() - c)
        if ts[-1] > stop: break
    return min(ts)

def timing(again=False):
    """again=True: time every pool once more and keep, per quantity, the smaller CPU time (the minimum over passes is
    the usual estimate when other load on the machine can only slow a run down)."""
    files = [f for f in glob.glob(os.path.join(OUT, "*_*_*_*.json")) if again or "exact_cpu_quiet" not in json.load(open(f))]
    for f in sorted(files, key=lambda f: (json.load(open(f))["width"] > 21, json.load(open(f))["n"] * 2 ** json.load(open(f))["width"])):
        rec = json.load(open(f)); pool = make(rec["geometry"], rec["strength"], rec["size"], rec["seed"]); st = setup(pool)
        prev = json.loads(json.dumps(rec)) if "exact_cpu_quiet" in rec else None
        def exact():                                            # search (chains and trees) + planning + pass, from the pool as built
            px = make(rec["geometry"], rec["strength"], rec["size"], rec["seed"]); c = cpu()
            if TREES:
                obj, kind, w = best_representation(px); rec["order"] = kind + (" " + min((k for k in w if k.startswith("chain")), key=w.get)[6:] if kind == "chain" else "")
                rec["width_built"] = w["chain as built"]; rec["width_chain"] = min(v for k, v in w.items() if k.startswith("chain"))
            else:
                w = reorder(px); obj = px; rec["order"] = min(w, key=w.get); rec["width_built"] = w["as built"]
            rec["search_cpu"] = cpu() - c
            rec["width"] = tw_alloc(obj, order="minfill", chunk="auto")[2]["width"]
        rec["exact_cpu_quiet"] = best(exact)
        if PILOT:
            from method_select import dry_run_work, pilot
            px = make(rec["geometry"], rec["strength"], rec["size"], rec["seed"]); obj, kind, _ = best_representation(px)
            rec["work"] = dry_run_work(obj); rec["pilot"] = pilot(pool, st)
        for name, m in rec["mc"].items():
            N = m["N"]; rng = np.random.default_rng(99)
            if name == "plain":
                m["cpu_quiet"] = best(lambda: mc_estimates(pool, N, rng))
            elif name == "ce":
                c = cpu(); mq = ce_tilt(st, 2000, np.random.default_rng(57)); m["pilot_cpu_quiet"] = cpu() - c
                m["cpu_quiet"] = best(lambda: estimate(st, N, rng, tilt=mq))
            else:
                m["cpu_quiet"] = best(lambda: estimate(st, N, rng, kappa=1.0 if name == "strat" else 2.0))
        rec["passes"] = rec.get("passes", 0) + 1
        if prev:
            if prev["exact_cpu_quiet"] < rec["exact_cpu_quiet"]:
                for k in ("exact_cpu_quiet", "search_cpu", "order", "width", "width_built"): rec[k] = prev[k]
            for name, m in rec["mc"].items():
                for k in ("cpu_quiet", "pilot_cpu_quiet"):
                    if k in m: m[k] = min(m[k], prev["mc"][name][k])
        json.dump(rec, open(f, "w"))
        print(f"{os.path.basename(f)}: exact {rec['exact_cpu_quiet']:.2f} s (order search {rec['search_cpu']:.2f} s, {rec['order']}, "
              f"{rec['width_built']:.1f} -> {rec['width']:.1f} bits); "
              + "; ".join(f"{k} {m['cpu_quiet']:.3f} s/run" for k, m in rec["mc"].items()), flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "time": timing(again="again" in a)       # 'trees': search chains and trees
    else:
        for k in range(1, len(a), 4): acc(a[k], a[k + 1], a[k + 2], int(a[k + 3]))

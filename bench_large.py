"""
Large-n check of the break-even (15 Nov 2026): coasts (footprints 2-3) of 1,000 regions, weak and strong, two pools each,
same methods as allocation_benchmark3 (exact pass with order search; plain, stratified and cross-entropy conditional MC;
is2 omitted at this size), R = 12 replications, single process, CPU seconds, both methods back to back.  Also, for
n = 30 ... 3,000, the exact E[J | tail] (number of paying regions in the tail), which Section 4.3's argument needs.
Run: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bench_large.py > bench_large.txt
"""
import json, os, time, math
import numpy as np
from complexity import tw_alloc
from hetero_benchmark import shock_share, tail_measures, mc_estimates, ALPHA
from mc_baselines import setup, estimate, ce_tilt
from allocation_benchmark2 import make, HERE
from chain_order import best_representation
from scaling_check import Indicator
from allocation_benchmark3_summary import FLOOR, UNIT
cpu = time.process_time; OUT = os.path.join(HERE, "bench_large"); os.makedirs(OUT, exist_ok=True)

def every_share_time(rmse, A, c_run, tol, base=0.0):
    x = (np.asarray(rmse) / np.maximum(tol * np.abs(A), FLOOR / UNIT)).max(); return base + c_run * x ** 2

import sys
PART_A = "skip_a" not in sys.argv
print("(a) E[J | tail], exact, coast strong/weak, one pool per size", flush=True)
for st_ in (("strong", "weak") if PART_A else ()):
    for n in (30, 100, 300, 1000, 3000):
        pool = make("coast", st_, str(n), n); obj, kind, _ = best_representation(pool); c = cpu()
        p, wq, _ = tw_alloc(Indicator(obj), order="minfill", chunk="auto"); F = np.cumsum(p); v = int(np.searchsorted(F, ALPHA - 1e-15))
        EJ = float(wq[:, v + 1:].sum() / (1 - F[v])); pi = wq[:, v + 1:].sum(1) / (1 - F[v])
        print(f"  {st_} n={n}: E[J|tail] {EJ:.1f}, n/E[J|tail] {n / EJ:.2f}, min_i P(X_i>0|tail) {pi.min():.3f} ({cpu() - c:.0f} s)", flush=True)

print("(b) coast n = 1000: exact vs best simulation, every share at 1% / 3%", flush=True)
for st_ in ("strong", "weak"):
    for seed in (1000, 1001):
        if os.path.exists(os.path.join(OUT, f"coast_{st_}_1000_{seed}_R{int(next((a[2:] for a in sys.argv if a.startswith('R=')), 12))}.json")): continue
        pool = make("coast", st_, "1000", seed); n = pool.n
        c = cpu(); px = make("coast", st_, "1000", seed); obj, kind, w = best_representation(px); p, wt, info = tw_alloc(obj, order="minfill", chunk="auto"); t_ex = cpu() - c
        v, tv, A = tail_measures(p, wt); S = setup(pool); R = int(next((a[2:] for a in sys.argv if a.startswith("R=")), 12)); res = {}
        rng = np.random.default_rng(1000 + seed); runs = []; c = cpu()
        for _ in range(R): runs.append(mc_estimates(pool, 10 ** 5, rng)[2])
        res["plain"] = (np.sqrt(((np.array(runs) - A) ** 2).mean(0)), (cpu() - c) / R, 0.0)
        for name, kw in ((("strat", {}),) if "noce" in sys.argv else (("strat", {}), ("ce", None))):
            rng = np.random.default_rng(23 + seed); base = 0.0
            if kw is None:
                c = cpu(); mq = ce_tilt(S, 2000, rng); base = cpu() - c; kw = dict(tilt=mq)
            runs = []; c = cpu()
            for _ in range(R): (pp, ww), _ = estimate(S, 10 ** 4, rng, **kw); runs.append(tail_measures(pp, ww)[2])
            res[name] = (np.sqrt(((np.array(runs) - A) ** 2).mean(0)), (cpu() - c) / R, base)
        out = {k: {tol: every_share_time(r, A, cr, tol, b) for tol in (0.01, 0.03)} for k, (r, cr, b) in res.items()}
        best = {tol: min(out[k][tol] for k in out) for tol in (0.01, 0.03)}
        p90 = {k: {tol: r_cr_b[1] * np.quantile(np.asarray(r_cr_b[0]) / np.maximum(tol * np.abs(A), FLOOR / UNIT), 0.9) ** 2 + r_cr_b[2] for tol in (0.01, 0.03)} for k, r_cr_b in res.items()}
        rec = dict(strength=st_, seed=seed, n=n, width=info["width"], exact=t_ex, share=shock_share(pool), sim=out, best=best, p90=p90, A=A.tolist(),
                   rmse={k: np.asarray(r).tolist() for k, (r, cr, b) in res.items()}, runs=R)
        json.dump(rec, open(os.path.join(OUT, f"coast_{st_}_1000_{seed}_R{R}.json"), "w"))
        print(f"  {st_} seed {seed}: width {info['width']:.1f}, exact {t_ex:.0f} s; best simulation every share 1% {best[0.01]:.0f} s "
              f"(ratio {best[0.01] / t_ex:.2f}), 3% {best[0.03]:.0f} s (ratio {best[0.03] / t_ex:.2f}); per method 1%: "
              + ", ".join(f"{k} {out[k][0.01]:.0f}" for k in out) + f"; 90th-percentile region, best: 1% {min(p90[k][0.01] for k in p90):.0f} s (ratio {min(p90[k][0.01] for k in p90) / t_ex:.2f}), 3% ratio {min(p90[k][0.03] for k in p90) / t_ex:.2f}", flush=True)

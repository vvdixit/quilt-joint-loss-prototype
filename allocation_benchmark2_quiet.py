"""
Quiet re-timing for Section 4.2 (review 4, 8 Nov 2026).  The main run (allocation_benchmark2.py) ran three pools at a time,
which slowed every timing by about 1.75x, and allocation_benchmark2_retime.py then re-timed only the exact pass, alone.
Here both methods are timed under the same conditions: one pool at a time, one process, nothing else running, CPU time,
best of three runs for each method.  The accuracy (RMSE over replications) is kept from the main run, since it does not
depend on timing.  Records exact_cpu_quiet and, per Monte Carlo method, cpu_quiet (per run; ce also pilot_cpu_quiet).
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 allocation_benchmark2_quiet.py
"""
import os, json, glob, time
import numpy as np
from complexity import tw_alloc, plan
from hetero_benchmark import mc_estimates
from mc_baselines import setup, estimate, ce_tilt
from allocation_benchmark2 import make, HERE

cpu = time.process_time

def best(f, k=3, stop=60.0):
    ts = []
    for _ in range(k):
        c = cpu(); f(); ts.append(cpu() - c)
        if ts[-1] > stop: break
    return min(ts)

if __name__ == "__main__":
    files = glob.glob(os.path.join(HERE, "bench2", "*.json"))
    big = lambda f: json.load(open(f))["width"] > 21                       # 7 x 7 grid and India: last
    for f in sorted(files, key=lambda f: (big(f), os.path.getsize(f))):
        rec = json.load(open(f)); pool = make(rec["geometry"], rec["strength"], rec["size"], rec["seed"]); st = setup(pool)
        rec["exact_cpu_quiet"] = best(lambda: tw_alloc(pool, order="minfill", chunk="auto"))
        for name, m in rec["mc"].items():
            N = m["N"]; rng = np.random.default_rng(99)
            if name == "plain":
                m["cpu_quiet"] = best(lambda: mc_estimates(pool, N, rng))
            elif name == "ce":
                c = cpu(); mq = ce_tilt(st, 2000, np.random.default_rng(57)); m["pilot_cpu_quiet"] = cpu() - c
                m["cpu_quiet"] = best(lambda: estimate(st, N, rng, tilt=mq))
            else:
                m["cpu_quiet"] = best(lambda: estimate(st, N, rng, kappa=1.0 if name == "strat" else 2.0))
        json.dump(rec, open(f, "w"))
        print(f"{os.path.basename(f)}: exact {rec['exact_cpu_quiet']:.2f} s (main run {rec.get('exact_cpu', rec['exact_time']):.2f}); "
              + "; ".join(f"{k} {m['cpu_quiet']:.3f} s/run (main {m.get('cpu', m['dt']):.3f})" for k, m in rec["mc"].items()), flush=True)

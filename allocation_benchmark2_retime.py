"""
Re-time the exact pass of every pool in bench2/*.json with tw_alloc(chunk="auto") (frequency batches sized to the largest
table, contraction paths cached), the same engineering pass review 3 asked of the Monte Carlo side.  Checks that the
allocations agree with the stored ones and records exact_cpu_auto / exact_time_auto (best of up to three runs) in each file.
Pools whose largest table exceeds 2^21 entries (7x7 grid, India) already ran with chunk 4, which "auto" also picks: kept.
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 allocation_benchmark2_retime.py
"""
import os, json, glob, time
import numpy as np
from complexity import tw_alloc, plan
from hetero_benchmark import tail_measures
from allocation_benchmark2 import make, HERE

if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(HERE, "bench2", "*.json")), key=os.path.getsize):
        rec = json.load(open(f)); pool = make(rec["geometry"], rec["strength"], rec["size"], rec["seed"]); walls, cpus = [], []
        if "exact_cpu_auto" in rec: continue
        if plan(pool, "all", "minfill") > 2 ** 21:                 # these already ran with chunk 4, which "auto" also picks
            print(f"{os.path.basename(f)}: chunk 4 either way, kept", flush=True); continue
        for rep in range(3):
            t0, c0 = time.perf_counter(), time.process_time(); p, w, info = tw_alloc(pool, order="minfill", chunk="auto")
            walls.append(time.perf_counter() - t0); cpus.append(time.process_time() - c0)
            if cpus[-1] > 60 or (cpus[-1] > 20 and rep >= 1): break
        A = tail_measures(p, w)[2]; diff = float(np.max(np.abs(A - np.array(rec["A"]))))
        rec.update(exact_cpu_auto=min(cpus), exact_time_auto=min(walls), exact_auto_diff=diff); json.dump(rec, open(f, "w"))
        print(f"{os.path.basename(f)}: chunk=32 cpu {rec.get('exact_cpu', rec['exact_time']):.2f} s -> auto {min(cpus):.2f} s "
              f"(x{rec.get('exact_cpu', rec['exact_time']) / min(cpus):.2f}); max |dA| {diff:.1e}", flush=True)

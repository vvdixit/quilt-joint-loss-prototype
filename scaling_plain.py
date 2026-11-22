"""Numbers for Section 4.3 / Proposition 4 (15 Nov 2026): (a) 1/p-bar = n / E[J] with p_i = P(X_i > 0) = 1 - exp(-t lambda_i^tot)
on the coasts of bench_large (one pool per size, seed n); (b) plain simulation time for every share within max(1%, USD 0.1m)
over exact time (exact_cpu_quiet, which includes the order search), medians over the ten bench3 pools per cell.
Run: python3 scaling_plain.py > scaling_plain.txt"""
import json, glob, numpy as np
from allocation_benchmark2 import make
from allocation_benchmark3_summary import FLOOR, UNIT
print("(a) unconditional fraction of paying regions, coasts")
for st in ("strong", "weak"):
    for n in (30, 100, 300, 1000, 3000):
        p = make("coast", st, str(n), n); lam = np.array(p.own, float)
        for S, mu in p.shocks:
            for i in S: lam[i] += mu
        q = 1 - np.exp(-p.t * lam); print(f"  {st} n={n}: mean P(X_i>0) {q.mean():.3f}, 1/p-bar {1 / q.mean():.2f}")
print("(b) plain simulation / exact, every share at 1% (bench3, ten pools per cell)")
for st in ("strong", "weak"):
    for n in (30, 100, 300):
        rs = [json.load(open(f)) for f in glob.glob(f"bench3/coast_{st}_{n}_*.json")]
        def t(r):
            A = np.abs(np.array(r["A"])); m = r["mc"]["plain"]; x = (np.array(m["rmse"]) / np.maximum(0.01 * A, FLOOR / UNIT)).max(); return m["cpu_quiet"] * x ** 2, x ** 2 * m["N"]
        T = np.array([t(r) for r in rs]); ex = np.array([r["exact_cpu_quiet"] for r in rs])
        print(f"  {st} n={n}: plain/exact median {np.median(T[:, 0] / ex):.0f}; plain draws for every share {np.median(T[:, 1]):.2e}")

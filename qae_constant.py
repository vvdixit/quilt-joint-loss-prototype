"""
Measured cost constant of amplitude estimation, and the fault-tolerant times rescaled to it.

The fault-tolerant estimates (qae_real.py, quantum_scaling.py) assume the ideal number of Grover iterates for relative error
delta on amplitude a:  N_it = C / (delta sqrt a)  with C = pi.  Our emulated estimators (500 repeats) measure C directly:
C = (relative RMSE) x (Grover iterates used) x sqrt(a), with iterates = (queries - shots) / 2 ~ queries / 2.
We take the median C over the four targets where quantum estimation wins (both pay, loss > 80m, loss above 80m,
exhaustion) in all five scenarios at 16,384 queries, for MLAE (>= 64 shots per depth) and IQAE, and rescale every quantum
time by C / pi and every break-even probability by (pi / C)^2.
Run: python3 qae_constant.py > qae_constant.txt
"""
import re, math, numpy as np
A = {}
for line in open("quantum_per_query25.txt"):
    m = re.match(r"\s+(adb-\S+)\s+(.+?)\s+a ([\d.e+-]+) \| QAE\s+([\d.]+)%", line)
    if m and "=== B" not in line: A.setdefault(("MLAE", m.group(1), m.group(2).strip()), (float(m.group(3)), float(m.group(4))))
amp = {(k[1], k[2]): v[0] for k, v in A.items()}
for line in open("quantum_iqae25.txt"):
    m = re.match(r"\s+(adb-\S+)\s+16384 (.+?)\s+\| IQAE\s+([\d.]+)% \[[^\]]*\] \S+\s+\(median queries (\d+)", line)
    if m: A[("IQAE", m.group(1), m.group(2).strip())] = (amp[(m.group(1), m.group(2).strip())], float(m.group(3)), int(m.group(4)))
C = {"MLAE": [], "IQAE": []}
print("estimator  scenario          target               a          RMSE    iterates   C = RMSE x iterates x sqrt(a)")
for key, v in sorted(A.items()):
    est, sc, tg = key
    if tg.startswith("E[L]"): continue
    a, r = v[0], v[1] / 100; q = v[2] if est == "IQAE" else 16384
    c = r * (q / 2) * math.sqrt(a); C[est].append(c)
    print(f"{est:9s}  {sc:17s} {tg:20s} {a:.3e} {100 * r:6.1f}% {q / 2:9.0f}   {c:6.2f}")
for est in C: print(f"median C, {est}: {np.median(C[est]):.2f}  (range {min(C[est]):.2f}-{max(C[est]):.2f}; ideal pi = 3.14)")
Cm = min(np.median(C["MLAE"]), np.median(C["IQAE"])); f = Cm / math.pi
print(f"\nused: C = {Cm:.2f} (the better estimator's median), so quantum times x {f:.2f} and break-even probabilities x {1 / f ** 2:.3f}\n")
print("Table 7 rescaled (qae_real.txt 'all of the above' rows, QAE at 1e5 / 1e6 / 1e8 T/s):")
def secs(tok, unit):
    return float(tok) * {"ms": 1e-3, "s": 1, "min": 60, "h": 3600, "d": 86400}[unit]
def fmt(s):
    for u, d in (("d", 86400), ("h", 3600), ("min", 60), ("s", 1)):
        if s >= d: return f"{s / d:.2g} {u}" if s / d < 10 else f"{s / d:.0f} {u}"
    return f"{s * 1e3:.0f} ms"
for line in open("qae_real.txt"):
    m = re.match(r"\s+all of the above\s+\|\s+\|\s+([\d.]+) (\w+)\s+([\d.]+) (\w+)\s+([\d.]+) (\w+)", line)
    if m:
        t = [secs(m.group(i), m.group(i + 1)) for i in (1, 3, 5)]
        print("  " + " / ".join(fmt(x) for x in t) + "  ->  " + " / ".join(fmt(x * f) for x in t))
    m = re.search(r"only below a = ([\d.e+-]+) at 1e\+05 T/s, ([\d.e+-]+) at 1e\+06 T/s, ([\d.e+-]+) at 1e\+08", line)
    if m: print("  break-even a (1e5 / 1e6 / 1e8): " + " / ".join(m.groups()) + "  ->  " + " / ".join(f"{float(x) / f ** 2:.0e}" for x in m.groups()))

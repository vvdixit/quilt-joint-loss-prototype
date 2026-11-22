"""
Interval-rule tally for importance-sampled MLAE against the stronger classical baselines: combines strong_classical.txt (best
classical per cell with its 95% interval) with quantum_is25_mlae_ci.txt (MLAE with its 95% interval).  WIN / LOSS when the
intervals do not overlap, else tie (the rule used everywhere else).
Run: python3 strong_classical_tally.py > strong_classical_tally.txt
"""
import re
ml = {}
for l in open("quantum_is25_mlae_ci.txt"):
    m = re.match(r"MLCI (\S+) 16384 (.+?) \| ([\d.]+) \[([\d.]+),([\d.]+)\]", l)
    if m: ml[(m.group(1), m.group(2).strip())] = tuple(map(float, m.group(3, 4, 5)))
t = {"WIN ": 0, "tie ": 0, "LOSS": 0}
for l in open("strong_classical.txt"):
    m = re.match(r"\s+(adb-\S+)\s+(.+?)\s*\| best classical\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\]", l)
    if not m: continue
    k = (m.group(1), m.group(2).strip()); c = tuple(map(float, m.group(3, 4, 5))); q = ml[k]
    v = "WIN " if q[2] < c[1] else ("LOSS" if q[1] > c[2] else "tie "); t[v] += 1
    print(f"  {k[0]:17s} {k[1]:19s} | best classical {c[0]:6.2f}% [{c[1]:5.2f},{c[2]:5.2f}] | IS-MLAE {q[0]:6.2f}% [{q[1]:5.2f},{q[2]:5.2f}] {v}")
print(f"\n  IS-MLAE tally (interval rule): {t}")

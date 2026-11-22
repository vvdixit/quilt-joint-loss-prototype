"""
Interval-rule tally of importance-sampled QAE with the normaliser W' bounded WITHOUT the exact pass (quantum_is25_bound.txt,
MLAE and IQAE with 95% bootstrap intervals) against the stronger classical baselines of strong_classical.txt (best of the
brief's four and power-tilted importance sampling, chosen per cell after the fact, with 95% intervals).  WIN / LOSS when the
intervals do not overlap, else tie.  Also restates the base-scenario 4,096 / 65,536-query rows against the brief's four.
Run: python3 strong_classical_tally_bound.py > strong_classical_tally_bound.txt
"""
import re
q = {}; base = []
for l in open("quantum_is25_bound.txt"):
    m = re.match(r"\s+(adb-\S+)\s+(\d+) (.+?)\s+a .*IS-IQAE\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\] (\S+)\s*\| IS-MLAE\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\] (\S+)", l)
    if not m: continue
    k = (m.group(1), m.group(3).strip()); B = int(m.group(2))
    if B == 16384: q[k] = (tuple(map(float, m.group(4, 5, 6))), tuple(map(float, m.group(8, 9, 10))))
    else: base.append((B, k[1], m.group(7), m.group(11)))
t = {e: {"WIN ": 0, "tie ": 0, "LOSS": 0} for e in ("IS-MLAE", "IS-IQAE")}
for l in open("strong_classical.txt"):
    m = re.match(r"\s+(adb-\S+)\s+(.+?)\s*\| best classical\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\]", l)
    if not m: continue
    k = (m.group(1), m.group(2).strip()); c = tuple(map(float, m.group(3, 4, 5))); qi, qm = q[k]
    vd = lambda x: "WIN " if x[2] < c[1] else ("LOSS" if x[1] > c[2] else "tie ")
    t["IS-MLAE"][vd(qm)] += 1; t["IS-IQAE"][vd(qi)] += 1
    print(f"  {k[0]:17s} {k[1]:19s} | best classical {c[0]:6.2f}% [{c[1]:5.2f},{c[2]:5.2f}] | W' IS-MLAE {qm[0]:6.2f}% {vd(qm)} | W' IS-IQAE {qi[0]:6.2f}% {vd(qi)}")
print(f"\n  W' tally against the stronger baselines (interval rule): {t}")
print("\n  base scenario, other budgets, against the brief's four (from quantum_is25_bound.txt): " + "; ".join(f"{B} {tg}: IQAE {vi.strip()}, MLAE {vm.strip()}" for B, tg, vi, vm in base))

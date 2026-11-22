"""
Stronger classical baselines for the importance-sampled quantum result (Annex A14).

For each of the 25 benchmark cells at 16,384 paths, 500 repeats (seeds 10,000 + r): the best of
  (a) the brief's four samplers (quantum_is25.txt 'best' column),
  (b) importance sampling from the quantum loader's own family q = (1 - lam) p + lam p L / E[L], lam on a grid,
  (c) stronger power tilts q = (1 - lam) p + lam p L^g / E[L^g], g in {1, 2, 3, 4, 6, 8, 10, 12}, lam in {0.1, 0.2, 0.3, 0.5, 0.8, 0.95},
chosen PER CELL AFTER THE FACT (favours classical), with a 95% bootstrap interval; against importance-sampled MLAE and IQAE
from quantum_is25.txt (same circuits, simulated at full depth in full_depth_is.txt).  Verdict: WIN / LOSS when the
intervals do not overlap, else tie.
Not included, by design: estimators that use more of the model than sampling (conditioning on shared-event counts, or the
exact pass itself, which gives the bond's answers outright in 1.7 ms); the per-query test is against samplers.
Run: python3 strong_classical.py > strong_classical.txt   (about 1 h)
"""
import math, re, numpy as np
from adb_model import SCENARIOS, PathSampler, annual_state_distribution, term_distribution, targets_from_distribution, TARGET_NAMES
R, N, NB = 500, 16384, 2000
boot = np.random.default_rng(7)
def ci(rel):
    sq = rel ** 2; bs = np.sqrt(sq[boot.integers(0, len(sq), (NB, len(sq)))].mean(1))
    return 100 * math.sqrt(sq.mean()), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
def run(S, q, ex):
    qc = np.cumsum(q); est = []
    for r in range(R):
        rng = np.random.default_rng(10_000 + r); st = np.searchsorted(qc, rng.random((N, 3)), side="right").clip(0, 99)
        w = np.prod(S.annual[st] / q[st], axis=1); est.append((S._path_targets(st) * w[:, None]).mean(0))
    return np.array(est) / ex - 1                                        # (R, 5) relative errors
qis = {}
for l in open("quantum_is25.txt"):
    m = re.match(r"\s+(adb-\S+)\s+16384 (.{19}).*IS-IQAE\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\].*IS-MLAE\s+([\d.]+)%.*best (\S+)\s+([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\]", l)
    if m: qis[(m.group(1), m.group(2).strip())] = m.groups()[2:]
print(f"R = {R}; N = {N}; RMSE % [95% bootstrap]; best classical chosen per cell after the fact\n")
tally = {"IS-MLAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}, "IS-IQAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}}
for name, sc in SCENARIOS.items():
    S = PathSampler(sc); ex = np.array(targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc))
    cands = {}
    for g in (1, 2, 3, 4, 6, 8, 10, 12):
        for lam in ((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8) if g == 1 else (0.1, 0.2, 0.3, 0.5, 0.8, 0.95)):
            t = S.annual * S.L ** g; t = t / t.sum(); q = (1 - lam) * S.annual + lam * t
            cands[f"L^{g} lam {lam}"] = run(S, q, ex)
    for n in range(5):
        key = (name, TARGET_NAMES[n]); iq, iql, iqh, ml, bn, br, brl, brh = qis[key]
        best = min(cands, key=lambda c: math.sqrt((cands[c][:, n] ** 2).mean())); c = ci(cands[best][:, n])
        if float(br) < c[0]: c, best = (float(br), float(brl), float(brh)), f"brief {bn}"
        # MLAE interval is not printed in quantum_is25.txt; recompute from its run is not stored -> use point vs interval
        vi = "WIN " if float(iqh) < c[1] else ("LOSS" if float(iql) > c[2] else "tie ")
        vm = "WIN " if float(ml) < c[1] else ("LOSS" if float(ml) > c[2] else "tie ")
        tally["IS-IQAE"][vi] += 1; tally["IS-MLAE"][vm] += 1
        print(f"  {name:17s} {TARGET_NAMES[n]:19s} | best classical {c[0]:6.2f}% [{c[1]:5.2f},{c[2]:5.2f}] ({best:16s}) | IS-MLAE {float(ml):6.2f}% {vm} | IS-IQAE {float(iq):6.2f}% [{float(iql):5.2f},{float(iqh):5.2f}] {vi}", flush=True)
print(f"\n  tally: {tally}")
print("  (IS-MLAE verdict compares its point RMSE with the classical interval; its own interval is in quantum_is25 only as a point)")

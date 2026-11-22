"""
Importance-sampled quantum amplitude estimation (IS-QAE) on the 25 benchmark cells.

Loader: the three ANNUAL registers are loaded from the brief's own importance-sampling proposal (the annual law tilted
toward loss, q_lam = (1 - lam) p + lam p L / E[L]; the brief uses lam = 0.5), NOT from the exact three-year distribution.
The payoff qubit is rotated so that P(good | path) = f(path) w(path) / W, with w = prod_years p/q the likelihood ratio and
W = max over paying paths of f w.  Then the amplitude is a' = E_q[f w] / W = mu / W, the target mu = a' W exactly, and a
relative error on a' is the same relative error on mu.  lam is chosen from a grid to MINIMISE W, which depends only on the
loader and the payoff, not on the answer.  Estimation: IQAE (Grinko et al. 2021; the version of quantum_iqae25.py) and MLAE
(>= 64 shots per depth), emulated from the verified law sin^2((2k+1) theta'), 500 repeats, at 16,384 queries; samplers as in
quantum_per_query25.py (best of the brief's four, 500 repeats, seeds 10,000 + r).  Also the base scenario at 4,096 / 65,536.
Here the weight w and the rotation are not built as a circuit (their cost is estimated in qae_is_cost); gate_is_weight.py
later builds the loader and weight from gates for the W' run (quantum_is25_bound.py) and checks them on all 10^6 paths.
Run: python3 quantum_is25.py > quantum_is25.txt
"""
import math, itertools, numpy as np, warnings
warnings.filterwarnings("ignore")
src = open("quantum_iqae25.py").read(); exec(src.split('print(f"R = ')[0])          # iqae, mlae, schedule, rmse_ci, samplers, verdict
from adb_model import PathSampler
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
idx = np.array(list(itertools.product(range(100), repeat=3)))

def is_amplitudes(sc):
    S = PathSampler(sc); p = S.annual; F = S._path_targets(idx).astype(float); P = np.prod(p[idx], axis=1)
    L1, L2 = losses(sc); Lm = (L1 + L2).max()
    F[:, 0] /= Lm; F[:, 3] /= (Lm - PRINCIPAL)                                          # payoffs in [0, 1]
    out = []
    for j in range(5):
        f = F[:, j]; mu = float((P * f).sum()); best = None
        for lam in LAMS:
            t = p * S.L; t = t / t.sum(); q = (1 - lam) * p + lam * t
            if (q[p > 0] <= 0).any(): continue
            Q = np.prod(q[idx], axis=1); m = f > 0; W = float((f[m] * P[m] / Q[m]).max())
            if best is None or W < best[0]: best = (W, lam)
        out.append((mu, mu / best[0], best[1]))
    return out

print(f"R = {R}; RMSE % [95% bootstrap]; verdict vs best of the brief's four samplers from non-overlapping intervals\n")
for title, cells in (("A. All 25 benchmark cells at 16,384 queries", [(nm, 16384) for nm in SCENARIOS]),
                     ("B. Base scenario, other budgets", [("adb-base", B) for B in (4096, 65536)])):
    print("=== " + title + " ==="); tally = {e: {"WIN ": 0, "tie ": 0, "LOSS": 0} for e in ("IS-IQAE", "IS-MLAE")}
    for name, B in cells:
        sc = SCENARIOS[name]; ex, amp = amplitudes(sc); S = samplers(sc, ex, B); isa = is_amplitudes(sc)
        for n in range(5):
            best = min(S, key=lambda z: math.sqrt((S[z][:, n] ** 2).mean())); br = rmse_ci(S[best][:, n])
            mu, a2, lam = isa[n]; ri, rm, qmed, kmax = run_cell(a2, B); vi, vm = verdict(ri, br), verdict(rm, br)
            tally["IS-IQAE"][vi] += 1; tally["IS-MLAE"][vm] += 1
            print(f"  {name:17s} {B:6d} {TARGET_NAMES[n]:19s} a {amp[n]:.2e} -> a' {a2:.2e} (lam {lam}) | IS-IQAE {ri[0]:6.2f}% [{ri[1]:5.2f},{ri[2]:5.2f}] {vi} | IS-MLAE {rm[0]:6.2f}% {vm} | best {best:10s} {br[0]:6.2f}% [{br[1]:5.2f},{br[2]:5.2f}]", flush=True)
    print(f"  tally: {tally}\n")

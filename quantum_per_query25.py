"""
Accuracy per query on all 25 benchmark cells (5 scenarios x 5 targets), with intervals and a schedule-sensitivity check.

Quantum: ideal amplitude estimation on the exact 8-qubit circuits of quantum_per_query.py (statevector-verified there for
k = 0..3: P(good | Q^k A) = sin^2((2k+1) theta)); for larger k the shots are sampled from that verified law (an emulation
of the estimator, not a circuit run; full_depth_circuits.py later reran every shot from the circuit statevector at its
depth and reproduced every number).  The loader holds the exact three-year distribution, so this tests the ESTIMATION
step only.  MLAE (Suzuki et al. 2020), schedule k in {0,1,2,4,...,2^m} with m the largest giving >= S shots per k
(S = 64 in the proposal; 16 and 32 reported as sensitivity).  Query = one oracle call (2k+1 per shot).
Samplers: the brief's four (adb_model.PathSampler), same budget in paths.  R = 500 repeats on BOTH sides; RMSE with a
95% bootstrap interval (2,000 resamples).  A cell is a WIN / LOSS when the two intervals do not overlap, else a TIE.
Run: python3 quantum_per_query25.py > quantum_per_query25.txt   (about 15 min)
"""
import math, numpy as np, warnings
warnings.filterwarnings("ignore")
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, losses, PRINCIPAL, TARGET_NAMES, PathSampler

R, NB = 500, 2000
rng = np.random.default_rng(20261121)
GRID = np.linspace(1e-6, math.pi / 2 - 1e-6, 100001)
def mlae(hits, shots, ks, grid=GRID):
    ll = np.zeros_like(grid)
    for h, k in zip(hits, ks):
        q = np.clip(np.sin((2 * k + 1) * grid) ** 2, 1e-300, 1 - 1e-16); ll += h * np.log(q) + (shots - h) * np.log1p(-q)
    i = int(np.argmax(ll))
    if grid is GRID: return mlae(hits, shots, ks, np.linspace(grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)], 2001))
    return math.sin(grid[i]) ** 2
def schedule(B, S):
    best = None
    for m in range(14):
        ks = [0] + [2 ** j for j in range(m + 1)]; tot = sum(2 * k + 1 for k in ks)
        if B // tot >= S: best = (ks, B // tot)
    return best
def rmse_ci(rel):  # rel = relative errors, length R
    sq = rel ** 2; r = math.sqrt(sq.mean()); bs = np.sqrt(sq[rng.integers(0, len(sq), (NB, len(sq)))].mean(1))
    return 100 * r, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
def amplitudes(sc):
    term = term_distribution(annual_state_distribution(sc)); ex = targets_from_distribution(term, sc)
    L1, L2 = losses(sc); L = L1 + L2; Lm = L.max()
    f = [L / Lm, ((L1 > 0) & (L2 > 0)) * 1.0, (L > PRINCIPAL) * 1.0, np.maximum(L - PRINCIPAL, 0) / (Lm - PRINCIPAL), ((L1 == PRINCIPAL) & (L2 == PRINCIPAL)) * 1.0]
    return ex, [float((term * fi).sum()) for fi in f]
def qae(a, B, S):
    ks, shots = schedule(B, S); th = math.asin(math.sqrt(a)); P = [math.sin((2 * k + 1) * th) ** 2 for k in ks]
    est = np.array([mlae([rng.binomial(shots, x) for x in P], shots, ks) for _ in range(R)])
    return est / a - 1, shots * sum(2 * k + 1 for k in ks), ks[-1]
def samplers(sc, ex, B):
    out = {}
    for nm in ("monte_carlo", "sobol", "stratified", "importance"):
        est = []
        for r in range(R):
            e = getattr(PathSampler(sc, seed=10_000 + r), nm)(B); est.append(e[0] if nm == "sobol" else e)
        out[nm] = np.array(est) / ex - 1
    return out
def verdict(q, b):
    return "WIN " if q[2] < b[1] else ("LOSS" if q[1] > b[2] else "tie ")

print(f"R = {R} repeats on both sides; RMSE % [95% bootstrap interval]; verdict from non-overlapping intervals\n")
print("=== A. All 25 benchmark cells at 16,384 queries / paths, schedule >= 64 shots per k ===")
tally = {"WIN ": 0, "tie ": 0, "LOSS": 0}
for name, sc in SCENARIOS.items():
    ex, amp = amplitudes(sc); S = samplers(sc, ex, 16384)
    for n in range(5):
        rel, q, kmax = qae(amp[n], 16384, 64); qr = rmse_ci(rel)
        best = min(S, key=lambda z: math.sqrt((S[z][:, n] ** 2).mean())); br = rmse_ci(S[best][:, n]); v = verdict(qr, br); tally[v] += 1
        print(f"  {name:17s} {TARGET_NAMES[n]:19s} a {amp[n]:.3e} | QAE {qr[0]:6.1f}% [{qr[1]:5.1f}, {qr[2]:5.1f}] (k<= {kmax}) | best {best:11s} {br[0]:6.1f}% [{br[1]:5.1f}, {br[2]:5.1f}] | ratio {br[0] / qr[0]:5.2f} {v}", flush=True)
print(f"  tally: {tally}\n")

print("=== B. Base scenario, three budgets, schedule sensitivity (>= 16 / 32 / 64 shots per k) ===")
sc = SCENARIOS["adb-base"]; ex, amp = amplitudes(sc)
for B in (4096, 16384, 65536):
    S = samplers(sc, ex, B)
    for n in range(5):
        best = min(S, key=lambda z: math.sqrt((S[z][:, n] ** 2).mean())); br = rmse_ci(S[best][:, n]); line = []
        for Smin in (16, 32, 64):
            rel, q, kmax = qae(amp[n], B, Smin); qr = rmse_ci(rel); line.append(f"S{Smin}: {qr[0]:6.1f}% [{qr[1]:5.1f},{qr[2]:5.1f}] {verdict(qr, br)}")
        print(f"  {B:6d} {TARGET_NAMES[n]:19s} best {best:11s} {br[0]:6.1f}% [{br[1]:5.1f},{br[2]:5.1f}] | " + " | ".join(line), flush=True)

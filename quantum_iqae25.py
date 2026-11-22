"""
Adaptive estimator check: iterative amplitude estimation (IQAE; Grinko, Gacon, Zoufal & Woerner 2021, Algorithm 1 with
Clopper-Pearson intervals, alpha = 0.05, 64 shots per round) on the 25 benchmark cells at 16,384 queries and on the base
scenario at 4,096 / 16,384 / 65,536.  IQAE chooses each Grover depth from the current interval, so it uses NO knowledge of
the answer and no fixed schedule; when the next depth would exceed the remaining budget it keeps sampling at its current depth, and it stops when
no further round fits.  Emulated from the
statevector-verified law P(good | Q^k A) = sin^2((2k+1) theta) (exact 8-qubit circuits of quantum_per_query.py; the loader
holds the exact distribution, so this tests estimation only).  Compared with MLAE (>= 64 shots per depth) and the best of
the brief's four samplers, 500 repeats each, 95% bootstrap intervals.  Sampler seeds 10,000 + r as in quantum_per_query25.py.
Run: python3 quantum_iqae25.py > quantum_iqae25.txt
"""
import math, numpy as np, warnings
from scipy.stats import beta
warnings.filterwarnings("ignore")
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, losses, PRINCIPAL, TARGET_NAMES, PathSampler

R, NB = 500, 2000
rng = np.random.default_rng(20261122)

def cp(h, n, a):
    lo = 0.0 if h == 0 else beta.ppf(a / 2, h, n - h + 1)
    hi = 1.0 if h == n else beta.ppf(1 - a / 2, h + 1, n - h)
    return lo, hi

def next_k(k, up, tl, tu, r=2):
    Ki = 4 * k + 2
    if tu - tl <= 0: return k, up
    Kmax = int(1 / (2 * (tu - tl))); K = Kmax - (Kmax - 2) % 4
    while K >= r * Ki:
        if math.floor(K * tl) == math.floor(K * tu):
            sl, su = K * tl - math.floor(K * tl), K * tu - math.floor(K * tu)
            if su <= 0.5 and sl <= 0.5: return (K - 2) // 4, True
            if sl > 0.5 and su > 0.5: return (K - 2) // 4, False
        K -= 4
    return k, up

def iqae(a_true, budget, alpha=0.05, shots=64, eps=1e-9):
    th_a = math.asin(math.sqrt(a_true)); T = math.ceil(math.log2(math.pi / (8 * eps)))
    tl, tu, k, up, q, h, n = 0.0, 0.25, 0, True, 0, 0, 0
    while True:
        k2, up2 = next_k(k, up, tl, tu)
        if k2 != k and q + shots * (2 * k2 + 1) <= budget: h, n = 0, 0; k, up = k2, up2   # move deeper only if it fits
        K = 4 * k + 2; cost = shots * (2 * k + 1)
        if q + cost > budget: break                                                       # else keep sampling at the current depth
        h += rng.binomial(shots, math.sin((2 * k + 1) * th_a) ** 2); n += shots; q += cost
        lo, hi = cp(h, n, alpha / T)
        if up: tmin, tmax = math.acos(1 - 2 * lo) / (2 * math.pi), math.acos(1 - 2 * hi) / (2 * math.pi)
        else:  tmin, tmax = 1 - math.acos(1 - 2 * hi) / (2 * math.pi), 1 - math.acos(1 - 2 * lo) / (2 * math.pi)
        nl, nu = (math.floor(K * tl) + tmin) / K, (math.floor(K * tu) + tmax) / K
        tl, tu = max(tl, nl), min(tu, nu)
        if tu - tl < eps: break
    return math.sin(2 * math.pi * (tl + tu) / 2) ** 2, q, k

GRID = np.linspace(1e-6, math.pi / 2 - 1e-6, 100001)
def mlae(hits, shots, ks, grid=GRID):
    ll = np.zeros_like(grid)
    for hh, kk in zip(hits, ks):
        p = np.clip(np.sin((2 * kk + 1) * grid) ** 2, 1e-300, 1 - 1e-16); ll += hh * np.log(p) + (shots - hh) * np.log1p(-p)
    i = int(np.argmax(ll))
    if grid is GRID: return mlae(hits, shots, ks, np.linspace(grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)], 2001))
    return math.sin(grid[i]) ** 2
def schedule(B, S=64):
    best = None
    for m in range(14):
        ks = [0] + [2 ** j for j in range(m + 1)]; tot = sum(2 * k + 1 for k in ks)
        if B // tot >= S: best = (ks, B // tot)
    return best
def amplitudes(sc):
    term = term_distribution(annual_state_distribution(sc)); ex = targets_from_distribution(term, sc)
    L1, L2 = losses(sc); L = L1 + L2; Lm = L.max()
    f = [L / Lm, ((L1 > 0) & (L2 > 0)) * 1.0, (L > PRINCIPAL) * 1.0, np.maximum(L - PRINCIPAL, 0) / (Lm - PRINCIPAL), ((L1 == PRINCIPAL) & (L2 == PRINCIPAL)) * 1.0]
    return ex, [float((term * fi).sum()) for fi in f]
def rmse_ci(rel):
    sq = rel ** 2; r = math.sqrt(sq.mean()); bs = np.sqrt(sq[rng.integers(0, len(sq), (NB, len(sq)))].mean(1))
    return 100 * r, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
def samplers(sc, ex, B):
    out = {}
    for nm in ("monte_carlo", "sobol", "stratified", "importance"):
        est = []
        for r in range(R):
            e = getattr(PathSampler(sc, seed=10_000 + r), nm)(B); est.append(e[0] if nm == "sobol" else e)
        out[nm] = np.array(est) / ex - 1
    return out
def verdict(q, b): return "WIN " if q[2] < b[1] else ("LOSS" if q[1] > b[2] else "tie ")
def run_cell(a, B):
    I = np.array([iqae(a, B) for _ in range(R)]); ri = rmse_ci(I[:, 0] / a - 1)
    ks, shots = schedule(B); th = math.asin(math.sqrt(a)); P = [math.sin((2 * k + 1) * th) ** 2 for k in ks]
    M = np.array([mlae([rng.binomial(shots, x) for x in P], shots, ks) for _ in range(R)]); rm = rmse_ci(M / a - 1)
    return ri, rm, int(np.median(I[:, 1])), int(np.max(I[:, 2]))

print(f"R = {R} repeats each; RMSE % [95% bootstrap]; verdict vs best sampler from non-overlapping intervals\n")
for title, cells in (("A. All 25 benchmark cells at 16,384 queries", [(nm, 16384) for nm in SCENARIOS]),
                     ("B. Base scenario, three budgets", [("adb-base", B) for B in (4096, 65536)])):
    print("=== " + title + " ==="); tally = {"IQAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}, "MLAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}}
    for name, B in cells:
        sc = SCENARIOS[name]; ex, amp = amplitudes(sc); S = samplers(sc, ex, B)
        for n in range(5):
            best = min(S, key=lambda z: math.sqrt((S[z][:, n] ** 2).mean())); br = rmse_ci(S[best][:, n])
            ri, rm, qmed, kmax = run_cell(amp[n], B); vi, vm = verdict(ri, br), verdict(rm, br); tally["IQAE"][vi] += 1; tally["MLAE"][vm] += 1
            print(f"  {name:17s} {B:6d} {TARGET_NAMES[n]:19s} | IQAE {ri[0]:6.1f}% [{ri[1]:5.1f},{ri[2]:5.1f}] {vi} (median queries {qmed}, k max {kmax}) | MLAE-64 {rm[0]:6.1f}% {vm} | best {best:10s} {br[0]:6.1f}% [{br[1]:5.1f},{br[2]:5.1f}]", flush=True)
    print(f"  tally: {tally}\n")

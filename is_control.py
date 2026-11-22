"""
Controls for the importance-sampled QAE result (Annex A14).

1. Classical importance sampling with the SAME proposal family q_lam = (1 - lam) p + lam p L / E_p[L_annual] that the quantum
   loader uses: 16,384 paths, 500 repeats (seeds 10,000 + r), every scenario and target; at the lam the quantum run used
   (minimum W) and at the best lam on a grid chosen after the fact (favours classical).  Also a stronger tilt q ~ p L^g.
2. W without enumeration: the quantum payoff needs W >= max over paying paths of f w, w = prod_y p/q.  Because f depends
   on the path only through the capped three-year state, W is the max-product (tropical) version of the exact pass:
   M_t(s) = max over paths reaching s of sum_y log(p/q), computed year by year on the same 100-state lattice, then
   W = max_s f(s) exp(M_3(s)).  We check it equals the value found by enumerating all 10^6 paths, and report the naive
   bound (max_s p/q)^3, which would make the amplitude smaller than plain loading.
Run: python3 is_control.py > is_control.txt
"""
import itertools, math, numpy as np
from adb_model import SCENARIOS, PathSampler, annual_state_distribution, term_distribution, targets_from_distribution, losses, PRINCIPAL, TARGET_NAMES
R, N = 500, 16384
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
idx = np.array(list(itertools.product(range(100), repeat=3)))

def q_of(S, lam, g=1.0):
    t = S.annual * S.L ** g; t = t / t.sum(); return (1 - lam) * S.annual + lam * t
def cis(S, q, ex):
    qc = np.cumsum(q); est = []
    for r in range(R):
        rng = np.random.default_rng(10_000 + r); st = np.searchsorted(qc, rng.random((N, 3)), side="right").clip(0, 99)
        w = np.prod(S.annual[st] / q[st], axis=1); est.append((S._path_targets(st) * w[:, None]).mean(0))
    e = np.array(est); return 100 * np.sqrt(((e / ex - 1) ** 2).mean(0))
def payoff(S, sc):
    F = S._path_targets(idx); L1, L2 = losses(sc); Lm = (L1 + L2).max(); F[:, 0] /= Lm; F[:, 3] /= (Lm - PRINCIPAL); return F

print("1. Classical importance sampling, 16,384 paths, 500 repeats: relative RMSE %")
print(f"{'scenario':17s} {'target':19s} {'lam (quantum)':>13s} {'IS @ that lam':>13s} {'best lam':>8s} {'IS @ best':>9s} {'tilt L^4':>9s}")
for name, sc in SCENARIOS.items():
    S = PathSampler(sc); ex = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
    F = payoff(S, sc); P = np.prod(S.annual[idx], axis=1)
    grid = {lam: cis(S, q_of(S, lam), ex) for lam in LAMS[1:]}
    strong = cis(S, q_of(S, 0.5, 4.0), ex)
    for j in range(5):
        f = F[:, j]; m = f > 0; Wbest = None
        for lam in LAMS:
            Q = np.prod(q_of(S, lam)[idx], axis=1); W = (f[m] * P[m] / Q[m]).max()
            if Wbest is None or W < Wbest[0]: Wbest = (W, lam)
        lq = Wbest[1]; at = grid[lq][j] if lq in grid else float("nan"); bl = min(grid, key=lambda l: grid[l][j])
        print(f"{name:17s} {TARGET_NAMES[j]:19s} {lq:13.1f} {at:12.1f}% {bl:8.1f} {grid[bl][j]:8.1f}% {strong[j]:8.1f}%", flush=True)

print("\n2. W by a max-product pass over the capped three-year lattice, against enumeration of all 10^6 paths")
for name, sc in SCENARIOS.items():
    S = PathSampler(sc); F = payoff(S, sc); P = np.prod(S.annual[idx], axis=1)
    A, B_, R1, R2 = np.indices((5, 5, 2, 2)); flat = lambda a, b, r1, r2: ((a * 5 + b) * 2 + r1) * 2 + r2
    term_states = idx                                       # not used below; DP on the 100 annual states
    for j, lam in ((1, 0.2), (4, 0.3), (0, 0.3), (2, 0.3), (3, 0.3)):
        q = q_of(S, lam); lr = np.log(S.annual / q)
        M = np.full((5, 5, 2, 2), -np.inf); M[0, 0, 0, 0] = 0.0
        ann = np.array(np.unravel_index(np.arange(100), (5, 5, 2, 2))).T
        for _ in range(3):
            M2 = np.full_like(M, -np.inf)
            for (a, b, r1, r2), v in np.ndenumerate(M):
                if v == -np.inf: continue
                na = np.minimum(a + ann[:, 0], 4); nb = np.minimum(b + ann[:, 1], 4); n1 = np.minimum(r1 + ann[:, 2], 1); n2 = np.minimum(r2 + ann[:, 3], 1)
                np.maximum.at(M2, (na, nb, n1, n2), v + lr)
            M = M2
        L1, L2 = losses(sc); L = L1 + L2; Lm = L.max()
        fs = [L / Lm, ((L1 > 0) & (L2 > 0)) * 1.0, (L > PRINCIPAL) * 1.0, np.maximum(L - PRINCIPAL, 0) / (Lm - PRINCIPAL), ((L1 == PRINCIPAL) & (L2 == PRINCIPAL)) * 1.0][j]
        W_dp = float(np.max(np.where(fs > 0, fs * np.exp(M), 0)))
        f = F[:, j]; m = f > 0; Q = np.prod(q[idx], axis=1); W_en = float((f[m] * P[m] / Q[m]).max())
        naive = float((S.annual / q).max() ** 3) * float(fs.max()); mu = float((P * f).sum())
        print(f"  {name:17s} {TARGET_NAMES[j]:19s} lam {lam}: W max-product {W_dp:.6g}, enumerated {W_en:.6g} (rel diff {abs(W_dp / W_en - 1):.1e}); "
              f"amplitude gain a'/a = {1 / W_dp:.2f} (naive bound (max p/q)^3: {1 / naive:.2f})", flush=True)

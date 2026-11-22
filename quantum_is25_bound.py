"""
IS-QAE with a normaliser W' computed WITHOUT the exact pass (answers: "25 of 25 needs W from the exact max-product pass").

quantum_is25.py rotates the payoff qubit by f(path) w(path) / W with W = max over paths of f w, found by enumerating the
capped three-year lattice (the same width as the exact pass).  Any W' >= W also gives a valid estimator, with amplitude
a'' = mu / W' (smaller, so less gain).  Here W' uses only what the loader already needs, the ANNUAL law p, the proposal q
and each year's per-country uncapped payout u_i(y), plus the payoff rule:
  1. every target's payoff is bounded by a monotone function phi(X1, X2) of the uncapped three-year sums X_i = sum_t u_i(y_t)
     (capping only lowers a payout: L_i <= min(X_i, principal); exhaustion needs X_i >= principal; payment needs X_i > 0);
  2. Chernoff decoupling: phi(X) <= c(theta) exp(theta . X) with c(theta) = max over a lattice SUPERSET of X (multiples of
     USD 2.5m up to three years of maximum payout) of phi(X) exp(-theta . X);
  3. f w <= c(theta) prod_t [w(y_t) exp(theta . u(y_t))]  =>  W' = min over theta of c(theta) (max_y w(y) exp(theta . u(y)))^3.
Cost: a 100-state annual table and a 2-parameter search; nothing three-year and nothing joint.  For an n-region pool the
annual maximum is itself a max over one year's joint state, which is a max-product over ONE year (a bound such as
mini-bucket can replace it); the three-year coupling never needs to be enumerated.
lam (the brief's proposal mix) re-chosen on a grid to minimise W'.  Checked: W' >= W in every cell.
Estimation and samplers exactly as quantum_is25.py (IQAE, MLAE >= 64 shots per depth, 500 repeats, best of the brief's four).
Run: python3 quantum_is25_bound.py > quantum_is25_bound.txt
"""
import math, itertools, numpy as np, warnings
warnings.filterwarnings("ignore")
src = open("quantum_iqae25.py").read(); exec(src.split('print(f"R = ')[0])
from adb_model import PathSampler
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TH = np.linspace(0, 0.25, 51)                       # per USD m
idx = np.array(list(itertools.product(range(100), repeat=3)))

def payoff_bounds(sc, Lm):
    P = PRINCIPAL / 1e6; g = 2.5
    u1 = (sc["eq_lim"] * (np.arange(100) // 20) / 4 + sc["rain_lim"] * ((np.arange(100) // 2) % 2)) / 1e6
    u2 = (sc["eq_lim"] * ((np.arange(100) // 4) % 5) / 4 + sc["rain_lim"] * (np.arange(100) % 2)) / 1e6
    X = np.arange(0, 3 * max(u1.max(), u2.max()) + g / 2, g); X1, X2 = np.meshgrid(X, X, indexing="ij")
    c1, c2 = np.minimum(X1, P), np.minimum(X2, P); Lm, s = Lm / 1e6, c1 + c2
    phi = [s / Lm, ((X1 > 0) & (X2 > 0)) * 1.0, (s > P) * 1.0, np.maximum(s - P, 0) / (Lm - P), ((X1 >= P) & (X2 >= P)) * 1.0]
    return u1, u2, X1, X2, phi

def w_bound(p, q, u1, u2, X1, X2, ph):
    w = np.where(p > 0, p / np.where(q > 0, q, 1), 0)
    best = math.inf
    for t1 in TH:
        E1 = np.exp(-t1 * X1)
        for t2 in TH:
            c = (ph * E1 * np.exp(-t2 * X2)).max()
            if c == 0: continue
            m = (w * np.exp(t1 * u1 + t2 * u2)).max()
            best = min(best, c * m ** 3)
    return best

def is_amplitudes_bound(sc):
    S = PathSampler(sc); p = S.annual; F = S._path_targets(idx).astype(float); Pp = np.prod(p[idx], axis=1)
    L1, L2 = losses(sc); Lm = (L1 + L2).max()
    F[:, 0] /= Lm; F[:, 3] /= (Lm - PRINCIPAL)
    u1, u2, X1, X2, phi = payoff_bounds(sc, Lm)
    out = []
    for j in range(5):
        f = F[:, j]; mu = float((Pp * f).sum()); bestB = bestE = None
        for lam in LAMS:
            t = p * S.L; t = t / t.sum(); q = (1 - lam) * p + lam * t
            if (q[p > 0] <= 0).any(): continue
            Wb = w_bound(p, q, u1, u2, X1, X2, phi[j])
            Q = np.prod(q[idx], axis=1); m = f > 0; We = float((f[m] * Pp[m] / Q[m]).max())       # check only
            if bestB is None or Wb < bestB[0]: bestB = (Wb, lam, We)
            if bestE is None or We < bestE: bestE = We
        Wb, lam, We_same = bestB
        assert Wb >= We_same * (1 - 1e-12), (j, Wb, We_same)
        out.append((mu, mu / Wb, lam, mu / bestE))
    return out

print(f"R = {R}; RMSE % [95% bootstrap]; verdict vs best of the brief's four samplers from non-overlapping intervals")
print("a = plain amplitude; a' = with exact W (quantum_is25); a'' = with the computable bound W' (this file)\n")
for title, cells in (("A. All 25 benchmark cells at 16,384 queries", [(nm, 16384) for nm in SCENARIOS]),
                     ("B. Base scenario, other budgets", [("adb-base", B) for B in (4096, 65536)])):
    print("=== " + title + " ==="); tally = {e: {"WIN ": 0, "tie ": 0, "LOSS": 0} for e in ("IS-IQAE", "IS-MLAE")}
    for name, B in cells:
        sc = SCENARIOS[name]; ex, amp = amplitudes(sc); S = samplers(sc, ex, B); isa = is_amplitudes_bound(sc)
        for n in range(5):
            best = min(S, key=lambda z: math.sqrt((S[z][:, n] ** 2).mean())); br = rmse_ci(S[best][:, n])
            mu, a3, lam, a2 = isa[n]; ri, rm, qmed, kmax = run_cell(a3, B); vi, vm = verdict(ri, br), verdict(rm, br)
            tally["IS-IQAE"][vi] += 1; tally["IS-MLAE"][vm] += 1
            print(f"  {name:17s} {B:6d} {TARGET_NAMES[n]:19s} a {amp[n]:.2e} | a' {a2:.2e} | a'' {a3:.2e} ({a3 / amp[n]:5.2f}x a, lam {lam}) | "
                  f"IS-IQAE {ri[0]:6.2f}% [{ri[1]:5.2f},{ri[2]:5.2f}] {vi} | IS-MLAE {rm[0]:6.2f}% [{rm[1]:5.2f},{rm[2]:5.2f}] {vm} | best {best:10s} {br[0]:6.2f}% [{br[1]:5.2f},{br[2]:5.2f}]", flush=True)
    print(f"  tally: {tally}\n")

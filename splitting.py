"""Subset simulation (Au & Beck 2001) on the ADB two-country model, path space = 3 annual states."""
import numpy as np
from adb_model import *
sc = SCENARIOS["adb-base"]; exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
annual = annual_state_distribution(sc).ravel(); cdf = np.cumsum(annual)
L1v, L2v = (x.ravel() for x in losses(sc))

def path_loss(states):                      # states (N,3) -> (L1, L2) capped term losses
    a = np.minimum((states // 20).sum(1), 4); b = np.minimum(((states // 4) % 5).sum(1), 4)
    r1 = np.minimum(((states // 2) % 2).sum(1), 1); r2 = np.minimum((states % 2).sum(1), 1)
    return sc["eq_lim"] * a / 4 + sc["rain_lim"] * r1, sc["eq_lim"] * b / 4 + sc["rain_lim"] * r2

def level_both(states):  L1, L2 = path_loss(states); return np.minimum(L1, L2)          # both exhausted <=> min >= 80m
def level_sum(states):   L1, L2 = path_loss(states); return L1 + L2                      # L > T

def subset_sim(level, target_thr, N=2000, p0=0.1, rng=None, strict=False):
    """Estimate P(level >= target_thr) (or > if strict). Returns (estimate, evaluations)."""
    rng = rng or np.random.default_rng()
    states = np.searchsorted(cdf, rng.random((N, 3)), side="right").clip(0, 99)
    g = level(states); evals = N; prob = 1.0
    for _ in range(50):
        done = (g > target_thr) if strict else (g >= target_thr)
        if done.mean() >= p0 or done.all():
            return prob * done.mean(), evals
        thr = np.sort(g)[::-1][int(p0 * N) - 1]              # (1-p0) quantile from above
        seeds = states[g >= thr]; prob *= (g >= thr).mean()
        if thr >= target_thr: return prob, evals
        # MCMC: from each seed, chain of length N/len(seeds): propose resampling one year, accept if level >= thr
        chains = int(np.ceil(N / len(seeds))); out = []
        cur = seeds.copy()
        for _ in range(chains):
            prop = cur.copy(); yr = rng.integers(0, 3, len(cur))
            prop[np.arange(len(cur)), yr] = np.searchsorted(cdf, rng.random(len(cur)), side="right").clip(0, 99)
            gp = level(prop); evals += len(cur)
            acc = gp >= thr; cur = np.where(acc[:, None], prop, cur); out.append(cur.copy())
        states = np.concatenate(out)[:N]; g = level(states)
    return prob * ((g > target_thr) if strict else (g >= target_thr)).mean(), evals

for name, level, thr, strict, ref in [("both_exhausted", level_both, 80e6, False, exact[4]), ("loss_exceeds", level_sum, 80e6, True, exact[2])]:
    print(f"\n{name}: exact = {ref:.4e}")
    print(f"{'N per level':>12s} {'mean evals':>11s} {'rel.RMSE (30 runs)':>19s} {'MC RMSE @ same evals':>21s} {'IS RMSE @ same evals':>21s}")
    col = 4 if name == "both_exhausted" else 2
    for N in (500, 2000, 8000, 32000):
        ests, evs = zip(*[subset_sim(level, thr, N=N, rng=np.random.default_rng(r), strict=strict) for r in range(30)])
        ests = np.array(ests); E = int(np.mean(evs))
        rm = np.sqrt(((ests - ref) ** 2).mean()) / ref
        mc = np.array([PathSampler(sc, seed=r).monte_carlo(E)[col] for r in range(10)]); im = np.array([PathSampler(sc, seed=r).importance(E)[col] for r in range(10)])
        f = lambda x: np.sqrt(((x - ref) ** 2).mean()) / ref
        print(f"{N:12,d} {E:11,d} {rm:19.1%} {f(mc):21.1%} {f(im):21.1%}")

"""
Gate-level structure of the importance weight for joint exhaustion (Annex A14), verified on all 10^6 paths.

The weight f w / W (w = prod_y p(s_y)/q(s_y)) factorises into four rotations, each a probability in [0, 1]:
  year y = 1, 2, 3: an ancilla g_y with sin^2 = r(s_y) exp(M_{y-1}(t_{y-1}) - M_y(t_y)), controlled on the running capped
                    state t_{y-1} (5 x 5 x 2 x 2 = 100 values) and the year's state s_y (100 values); t_y is computed by the
                    capped adders already in the payout oracle;
  final:            an ancilla g_4 with sin^2 = f(t_3) exp(M_3(t_3)) / W, controlled on t_3;
where M_y is the max-product (tropical) table of A14 and r = p/q.  The product telescopes to f w / W, and each factor is <= 1
because M_y(t_y) >= M_{y-1}(t_{y-1}) + log r(s_y) by construction.  The good state is g_1 g_2 g_3 g_4 = 1111.
Check: on all 10^6 paths, every factor lies in [0, 1] and the product equals f w / W; the resulting amplitude equals mu / W.
Cost of a DIRECT build (uniformly controlled Ry, Mottonen et al. 2005, one rotation and one CX per control pattern on
7 + 7 index qubits): reported below; the arithmetic route of qae_is_cost.txt is the cheaper one in T gates.
Run: python3 is_weight_check.py > is_weight_check.txt
"""
import itertools, math, numpy as np
from adb_model import SCENARIOS, PathSampler, losses, PRINCIPAL
sc = SCENARIOS["adb-base"]; S = PathSampler(sc); p = S.annual; lam = 0.3
t = p * S.L; t = t / t.sum(); q = (1 - lam) * p + lam * t; lr = np.log(p / q)
ann = np.array(np.unravel_index(np.arange(100), (5, 5, 2, 2))).T
def step(T, s):  # capped addition of annual state s to running state T (both as 4-tuples)
    return (min(T[0] + s[0], 4), min(T[1] + s[1], 4), min(T[2] + s[2], 1), min(T[3] + s[3], 1))
M = [{(0, 0, 0, 0): 0.0}]
for y in range(3):
    nxt = {}
    for T, v in M[-1].items():
        for k in range(100):
            u = step(T, ann[k]); nxt[u] = max(nxt.get(u, -np.inf), v + lr[k])
    M.append(nxt)
L1, L2 = losses(sc)
f = lambda T: float(L1[T] == PRINCIPAL and L2[T] == PRINCIPAL)
W = max(f(T) * math.exp(v) for T, v in M[3].items())
idx = np.array(list(itertools.product(range(100), repeat=3)))
Q = np.prod(q[idx], axis=1); P = np.prod(p[idx], axis=1)
worst_lo, worst_hi, err, amp = 1.0, 0.0, 0.0, 0.0
for n, path in enumerate(idx):
    T = (0, 0, 0, 0); prod = 1.0
    for y, k in enumerate(path):
        u = step(T, ann[k]); fac = math.exp(lr[k] + M[y][T] - M[y + 1][u]); prod *= fac
        worst_lo = min(worst_lo, fac); worst_hi = max(worst_hi, fac); T = u
    fac = f(T) * math.exp(M[3][T]) / W; prod *= fac; worst_hi = max(worst_hi, fac)
    target = f(T) * P[n] / Q[n] / W; err = max(err, abs(prod - target)); amp += Q[n] * prod
mu = float((P * np.array([f(step(step(step((0,0,0,0), ann[a]), ann[b]), ann[c])) for a, b, c in idx])).sum())
print(f"joint exhaustion, base scenario, lam {lam}: W = {W:.6g} (max-product), amplitude mu/W = {mu / W:.6e}, mu = {mu:.6e}")
print(f"all 10^6 paths: every factor in [{worst_lo:.3g}, {worst_hi:.6g}] (must lie in [0, 1]); max |product - f w / W| = {err:.1e}")
print(f"amplitude from the factorised circuit: {amp:.6e} (relative difference {abs(amp / (mu / W) - 1):.1e})")
reach = [len(M[y]) for y in range(4)]
print(f"reachable running states t_0..t_3: {reach}")
pats = 100 + 2 * (reach[1] * 100) + reach[3]
print(f"direct build: control patterns {pats} -> about {pats} single-qubit rotations and up to 2^14 x 2 + 2^7 x 2 = "
      f"{2 ** 14 * 2 + 2 ** 7 * 2} CX per application of A (uniformly controlled Ry on 7-qubit indices); "
      f"rotations at 47 T each: ~{pats * 47:.2e} T, against ~3.4e4 T for the arithmetic route (qae_is_cost.txt)")

"""
Scaling in the brief's own terms: the ADB two-peril model (earthquake, 4 quarter steps of USD 17.5m; rain trigger USD 10m)
extended to n countries, where the joint annual state space has 10^n states.  Every country keeps
the ADB marginals (Kyrgyz and Tajik earthquake laws alternating; rain 2% a year); only the sharing changes.

Two sharing geometries (all shocks fatal, three-year term):
  regional  countries in a chain (neighbours along a region): earthquake and rain shared events between NEIGHBOURS at the
            ADB pair rates (split over a country's neighbours), cross-peril neighbour events (0.002 per country),
            and three-country regional quake (0.001), storm (0.002) and compound (0.0005) events.
  all-pairs the brief's pairwise sharing between EVERY two countries, at the ADB pair rates split over n - 1 partners.
Exact pass: complexity.tw_alloc (loss distribution, VaR, TVaR and every country's TVaR share in one pass), shock chain
order from chain_order.best_representation.  n = 2 is checked against the brief's reference values.
For all-pairs the dry run gives the largest table; the pass runs while it is at most 2^24 states.
Run: python3 two_peril_scaling.py > two_peril_scaling.txt
"""
import math, time, itertools, numpy as np
from complexity import Pool, tw_alloc, plan
from chain_order import best_representation
from adb_model import compound_poisson_rates, TAILS, COND, Q_RAIN, REFERENCE
T, EQ_U, RAIN_U, ALPHA = 3.0, 7, 4, 0.995          # loss units of USD 2.5m

def pool(n, geometry):
    Ls, ws = [], []
    for i in range(n):
        L, lam = compound_poisson_rates(TAILS["KGZ"] if i % 2 == 0 else TAILS["TJK"]); Ls.append(L); ws.append(lam / L)
    c = 0.5 * (COND["TJK|KGZ"] * Ls[0] + COND["KGZ|TJK"] * Ls[1 % n]); mu = -math.log(1 - Q_RAIN); cr = 0.25 * mu
    eq = lambda i: 2 * i; rn = lambda i: 2 * i + 1; sh = []
    if geometry == "all-pairs":
        for i, j in itertools.combinations(range(n), 2):
            sh += [([eq(i), eq(j)], c / (n - 1)), ([rn(i), rn(j)], cr / (n - 1))]
    else:
        split = 1 if n == 2 else 2
        for i in range(n - 1):
            sh += [([eq(i), eq(i + 1)], c / split), ([rn(i), rn(i + 1)], cr / split)]
            if n > 2: sh += [([eq(i), rn(i + 1)], 0.002 / 2), ([rn(i), eq(i + 1)], 0.002 / 2)]
        for a in range(n - 2):
            w = range(a, a + 3)
            sh += [([eq(i) for i in w], 0.001), ([rn(i) for i in w], 0.002), (sorted([eq(i) for i in w] + [rn(i) for i in w]), 0.0005)]
    total = [v for i in range(n) for v in (Ls[i], mu)]; own = list(total)
    for S, r in sh:
        for u in S: own[u] -= r
    assert min(own) > 0
    caps = [4, 1] * n; sev = [x for i in range(n) for x in (ws[i], [1.0])]; unit = [EQ_U, RAIN_U] * n
    return Pool(caps, own, sev, sh, t=T, unit=unit)

def summary(p, w, n):
    s = np.arange(len(p)); F = np.cumsum(p); v = int(np.argmax(F >= ALPHA)); phi = np.where(s > v, 1.0, 0.0); phi[v] = (F[v] - ALPHA) / p[v]
    tvar = 2.5 * (phi * s * p).sum() / (1 - ALPHA); alloc = [2.5 * (phi * (w[2 * i] + w[2 * i + 1])).sum() / (1 - ALPHA) for i in range(n)]
    return 2.5 * (s * p).sum(), 2.5 * v, tvar, alloc, p

print("n = 2 check against the brief (base scenario): E[L], P(L > 80m), E[(L - 80m)+]")
P2 = pool(2, "regional"); obj, kind, _ = best_representation(P2); p, w, info = tw_alloc(obj, order="minfill")
s = np.arange(len(p)) * 2.5; ref = REFERENCE["adb-base"]
print(f"  E[L] {(s * p).sum() * 1e6:.6g} (brief {ref[0]:.6g}); P(L>80m) {p[s > 80].sum():.6g} (brief {ref[2]:.6g}); "
      f"E[(L-80m)+] {(np.maximum(s - 80, 0) * p).sum() * 1e6:.6g} (brief {ref[3]:.6g})\n")

print("Regional sharing (chain of countries): exact pass, one core")
print(f"{'n':>4s} {'sites':>6s} {'shocks':>7s} {'10^n states':>12s} {'largest table':>14s} {'time s':>8s} {'E[L] USDm':>10s} {'VaR':>7s} {'TVaR99.5':>9s} {'shares (first 3, USDm)':>26s}")
for n in (2, 3, 5, 10, 20, 50, 100):
    P = pool(n, "regional"); t0 = time.perf_counter(); obj, kind, _ = best_representation(P)
    p, w, info = tw_alloc(obj, order="minfill", chunk="auto"); dt = time.perf_counter() - t0
    el, var, tvar, alloc, _ = summary(p, w, n)
    print(f"{n:4d} {2 * n:6d} {len(P.shocks):7d} {'1e%d' % n:>12s} {2 ** info['width']:14.3g} {dt:8.2f} {el:10.2f} {var:7.1f} {tvar:9.1f}   " + ", ".join(f"{a:.1f}" for a in alloc[:3]) + f"  (sum {sum(alloc):.1f})", flush=True)

print("\nAll-pairs sharing (the brief's pairwise model between every two countries)")
for n in (2, 3, 4, 5, 6, 8, 10, 12, 16):
    P = pool(n, "all-pairs"); obj, kind, bits = best_representation(P); W = 2 ** min(bits.values())
    line = f"  n {n:3d}: largest table {W:10.3g} states"
    if W <= 2 ** 24:
        t0 = time.perf_counter(); p, w, info = tw_alloc(obj, order="minfill", chunk="auto"); dt = time.perf_counter() - t0
        el, var, tvar, alloc, _ = summary(p, w, n); line += f" | exact {dt:7.2f} s | E[L] {el:.2f}m, TVaR99.5 {tvar:.1f}m"
    else: line += " | exact pass not run (beyond 2^24 states): simulation territory"
    print(line, flush=True)

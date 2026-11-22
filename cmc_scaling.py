"""
Conditional Monte Carlo on shared-event counts for the per-query scaling study (Annex A16; the A8 estimator).

Same pools, targets and thresholds as qae_scaling_per_query.py (P(L > VaR_99.5), P(L > VaR_99.95)).  One draw = the counts
K_e of every shared-event type (Poisson, three-year term), optionally tilted to rate x kappa (weight
w = prod_e kappa^-K_e exp((kappa - 1) lam_e T)); given K the sites are independent, each site's level law v_i(K_i) is exact
(own events and severities integrated out, complexity.Pool.region_vectors), the loss law is their convolution, and the draw's
value is g(K) = P(L > v | K).  Relative variance per draw = E_q[(g w)^2] / mu^2 - 1, estimated from D = 4,000 draws per kappa
(kappa in {1, 1.5, 2, 3, 5, 8, 12, 20, 30}, best chosen after the fact, favouring classical; a kappa is used only if
its draws reproduce the exact mean within 10%, else its variance estimate is unreliable); RMSE at N = 16,384 draws = sqrt(relvar / N).
mu and thresholds from the exact pass.  Compared with the quantum estimators of qae_scaling_per_query.txt (MLAE and IQAE with
95% bootstrap intervals) and with the best tilted event simulation there; the classical RMSE here carries estimation noise
from the 4,000 draws (shown as a 95% bootstrap interval).
Run: python3 cmc_scaling.py > cmc_scaling.txt
"""
import math, re, time, numpy as np
src = open("two_peril_scaling.py").read(); exec(src.split('print("n = 2 check')[0])
from chain_order import reorder
N, D, KAPS = 16384, 4000, (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0)
rng = np.random.default_rng(2611)

q = {}
for l in open("qae_scaling_per_query.txt"):
    if not re.match(r"^(regional|all-pairs)", l): continue
    t = l.split("|"); g, n, tgt, mu = t[0].split()
    mc, tis = re.findall(r"([\d.]+)%", t[1])[:2]
    ml = re.findall(r"([\d.]+)% \[\s*([\d.]+),\s*([\d.]+)\]", t[3])
    q[(g, int(n), tgt)] = dict(mu=float(mu), tilted=float(tis), mlae=tuple(map(float, ml[0])), iqae=tuple(map(float, ml[1])))

def cmc(P, vs, mu):
    n = P.n; T = P.t
    sv = [np.array(P.region_vectors(i)) for i in range(n)]              # [K, level]
    inc = [[e for e, (S, m) in enumerate(P.shocks) if i in S] for i in range(n)]
    lam = np.array([m * T for S, m in P.shocks])
    out = {}
    for kap in KAPS:
        K = rng.poisson(lam * kap, size=(D, len(lam)))
        logw = (-np.log(kap) * K.sum(1) + (kap - 1) * lam.sum()) if kap != 1 else np.zeros(D)
        vals = np.zeros((D, len(vs)))
        for d in range(D):
            pmf = np.ones(1)
            for i in range(n):
                Ki = min(int(K[d, inc[i]].sum()), P.caps[i]); lv = sv[i][Ki]; u = P.unit[i]
                site = np.zeros(P.caps[i] * u + 1); site[::u] = lv; pmf = np.convolve(pmf, site)
            for j, v in enumerate(vs): vals[d, j] = pmf[v + 1:].sum()
        gw = vals * np.exp(logw)[:, None]
        for j in range(len(vs)):
            x = gw[:, j] / mu[j]; rv = (x ** 2).mean() - 1
            if rv <= 0 or abs(x.mean() - 1) > 0.1: continue          # draws do not reproduce the exact mean: variance estimate unreliable
            bs = [(x[b] ** 2).mean() - 1 for b in rng.integers(0, D, (400, D))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            if j not in out or rv < out[j][0]: out[j] = (rv, max(lo, 0), hi, kap)
    return out

print(f"N = {N}; conditional MC relvar from D = {D} draws per kappa; RMSE % (classical: 95% bootstrap over the D draws)\n")
print(f"{'sharing':9s} {'n':>3s} {'target':9s} | {'tilted event sim':>16s} {'cond. MC (kappa)':>28s} | {'MLAE':>22s} {'IQAE':>22s} | best classical / MLAE, IQAE")
tally = {"MLAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}, "IQAE": {"WIN ": 0, "tie ": 0, "LOSS": 0}}
for geom, ns in (("regional", (2, 5, 10, 20, 50, 100)), ("all-pairs", (2, 4, 6, 8))):
    for n in ns:
        t0 = time.perf_counter(); P = pool(n, geom); reorder(P)
        p, w, info = tw_alloc(P, order="minfill", chunk="auto"); F = np.cumsum(p)
        vs = [int(np.argmax(F >= 0.995)), int(np.argmax(F >= 0.9995))]; mu = [float(p[v + 1:].sum()) for v in vs]
        res = cmc(P, vs, mu)
        for j, tgt in enumerate(("VaR99.5", "VaR99.95")):
            Q = q[(geom, n, tgt)]; rv, lo, hi, kap = res[j]
            c = 100 * math.sqrt(rv / N); clo, chi = 100 * math.sqrt(lo / N), 100 * math.sqrt(hi / N)
            best = min(c, Q["tilted"]); blo, bhi = (clo, chi) if c <= Q["tilted"] else (Q["tilted"], Q["tilted"])
            vd = lambda e: "WIN " if e[2] < blo else ("LOSS" if e[1] > bhi else "tie ")
            vm, vi = vd(Q["mlae"]), vd(Q["iqae"]); tally["MLAE"][vm] += 1; tally["IQAE"][vi] += 1
            print(f"{geom:9s} {n:3d} {tgt:9s} | {Q['tilted']:15.2f}% {c:8.2f}% [{clo:5.2f},{chi:5.2f}] (k {kap:<3g}) | "
                  f"{Q['mlae'][0]:6.2f}% [{Q['mlae'][1]:5.2f},{Q['mlae'][2]:5.2f}] {Q['iqae'][0]:6.2f}% [{Q['iqae'][1]:5.2f},{Q['iqae'][2]:5.2f}] | "
                  f"{best / Q['mlae'][0]:5.2f} {vm} {best / Q['iqae'][0]:5.2f} {vi}  (mu exact {mu[j]:.3e} vs A16 {Q['mu']:.3e}; {time.perf_counter() - t0:.0f} s)", flush=True)
print(f"\ntally against the best of tilted event simulation and conditional MC: {tally}")

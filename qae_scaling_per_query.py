"""
Accuracy per query as the pool grows: the brief's two-peril model extended to n countries (two_peril_scaling.py pools,
regional sharing to 100 countries, all-pairs sharing to 8), quantum amplitude estimation against classical event simulation
at the SAME number of queries / draws (16,384).  Targets: pool tail probabilities P(L > VaR_99.5) and P(L > VaR_99.95)
(thresholds from the exact loss distribution at the nominal rates).

Proposal family (both sides): every event type's rate (own events and shared events) multiplied by kappa^s_e, with
  'count' family s_e = 1 for every type, 'site' family s_e = number of country-peril sites the event hits.
The likelihood ratio of a path is w = prod_e kappa^(-s_e N_e) exp((kappa^s_e - 1) lam_e T) (Poisson counts N_e).
Classical importance sampling: relative variance per draw, EXACTLY, from the exact solver at thinned rates:
  E_q[f w^2] = E_p[f w] = exp(sum_e lam_e T (kappa^s_e + kappa^-s_e - 2)) P_{lam / kappa^s}(f),   relvar = that / mu - 1,
  best kappa on a grid per family and target; RMSE = sqrt(relvar / N).  Plain Monte Carlo: relvar = (1 - mu) / mu.
Quantum, plain loading (structure-based loader of quantum_scaling.py; amplitude a = mu).
Quantum, importance-sampled loading (as Annex A14): amplitude a' = mu / W, W = max over paying paths of w
  = exp(sum_e (kappa^s_e - 1) lam_e T) kappa^(-M), M = min over paying configurations of sum_e s_e N_e.  M is computed
  EXACTLY by the exact solver: P_{lam eps^s}(f) = C eps^M (1 + O(eps)), slope of log P between eps = 1e-4 and 1e-5
  (rounded; residual printed).  kappa minimises W (needs no answer).  This W treats own events as count registers, an UPPER
  bound on the W of a loader that prepares each site's level directly, so a' is conservative.  The quantum side uses IS
  only when W < 1 (else plain loading), a choice that needs no knowledge of mu.
Estimators: MLAE (>= 64 shots per depth) and IQAE (quantum_iqae25.py), EMULATED from sin^2((2k+1) theta) at the exact
amplitude (circuits at this size are costed in quantum_scaling.txt, not built; full_depth_circuits.py shows circuit = law
at n = 2), 500 repeats, 95% bootstrap interval.  Verdict per estimator: WIN if its upper bound is below the classical RMSE
(classical RMSE is exact, no sampling), LOSS if the lower bound is above it.
Run: python3 qae_scaling_per_query.py > qae_scaling_per_query.txt
"""
import math, time, numpy as np, warnings
warnings.filterwarnings("ignore")
src = open("two_peril_scaling.py").read(); exec(src.split('print("n = 2 check')[0])
head = open("quantum_iqae25.py").read().split('print(f"R = ')[0]; exec(head)          # iqae, mlae, schedule, rmse_ci, rng
from chain_order import reorder
from complexity import tw_solve
import sys; GEOMS = (("regional", (2, 5, 10, 20, 50, 100)), ("all-pairs", (2, 4, 6, 8))) if len(sys.argv) < 2 else (("regional", (2, 5)),)
N = 16384; KAPPAS = [1.05, 1.1, 1.15, 1.2, 1.25, 1.35, 1.5, 1.75, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]; R = 500

def tilted(P, kap, fam):
    s = lambda S: 1 if fam == "count" else len(S)
    Q = Pool(P.caps, [o * kap for o in P.own], P.sev, [(S, mu * kap ** s(S)) for S, mu in P.shocks], t=P.t, unit=P.unit)
    return Q

def loss_pmf(P):
    p, info = tw_solve(P, "loss", order="minfill"); return np.ravel(p)

def exponent_sum(P, kap, fam, power):
    """sum_e lam_e T g(kappa^s_e) with g(x) = x - 1 (power 1) or x + 1/x - 2 (power 2)"""
    tot = 0.0
    for S, mu in [((i,), o) for i, o in enumerate(P.own)] + list(P.shocks):
        x = kap ** (1 if fam == "count" else len(S)); tot += mu * P.t * ((x - 1) if power == 1 else (x + 1 / x - 2))
    return tot

def tail(p, v): return float(p[v + 1:].sum())

def mlae_rmse(a):
    ks, shots = schedule(N); th = math.asin(math.sqrt(a)); P = [math.sin((2 * k + 1) * th) ** 2 for k in ks]
    return rmse_ci(np.array([mlae([rng.binomial(shots, x) for x in P], shots, ks) for _ in range(R)]) / a - 1)
def iqae_rmse(a): return rmse_ci(np.array([iqae(a, N)[0] for _ in range(R)]) / a - 1)

print(f"N = {N} queries (quantum) or draws (classical); RMSE %; quantum [95% bootstrap], classical exact\n")
hdr = (f"{'sharing':9s} {'n':>3s} {'target':10s} {'mu':>9s} | {'plain MC':>8s} {'best classical IS':>24s} | {'plain QAE':>9s} "
       f"{'W (family, kappa, M)':>27s} {'a used':>9s} | {'MLAE':>22s} {'IQAE':>22s} | best/MLAE, best/IQAE with verdicts")
print(hdr)
tally = {e: {"WIN ": 0, "tie ": 0, "LOSS": 0} for e in ("MLAE", "IQAE")}
for geom, ns in GEOMS:
    for n in ns:
        t0 = time.perf_counter(); P = pool(n, geom); reorder(P); p = loss_pmf(P); F = np.cumsum(p)
        vs = {"VaR99.5": int(np.argmax(F >= 0.995)), "VaR99.95": int(np.argmax(F >= 0.9995))}
        mu = {k: tail(p, v) for k, v in vs.items()}
        M = {}
        for fam in ("count", "site"):
            pe = {e: loss_pmf(tilted(P, e, fam)) for e in (1e-4, 1e-5)}
            for k, v in vs.items():
                sl = (math.log(tail(pe[1e-4], v)) - math.log(tail(pe[1e-5], v))) / math.log(10); M[(fam, k)] = (round(sl), sl - round(sl))
        cl = {}
        for fam in ("count", "site"):
            for kap in KAPPAS:
                pk = loss_pmf(tilted(P, 1 / kap, fam)); e2 = exponent_sum(P, kap, fam, 2)
                for k, v in vs.items():
                    tk = tail(pk, v)
                    if tk <= 0 or e2 + math.log(tk) - 2 * math.log(mu[k]) > 300: continue
                    rv = math.exp(e2 + math.log(tk) - 2 * math.log(mu[k])) - 1
                    if k not in cl or rv < cl[k][0]: cl[k] = (rv, fam, kap)
        for k in vs:
            m = mu[k]; mc = 100 * math.sqrt((1 - m) / (m * N)); rv, cf, ck = cl[k]; cis = 100 * math.sqrt(rv / N)
            best_c = min(mc, cis)
            Wb = None
            for fam in ("count", "site"):
                Mi, res = M[(fam, k)]
                for kap in np.exp(np.linspace(0, math.log(64), 2001))[1:]:
                    lw = exponent_sum(P, kap, fam, 1) - Mi * math.log(kap)
                    if lw > 700: break
                    if Wb is None or lw < Wb[0]: Wb = (lw, fam, kap, Mi, res)
            W = math.exp(Wb[0]); a = m / W if W < 1 else m
            qp = mlae_rmse(m); qm, qi = (mlae_rmse(a), iqae_rmse(a)) if W < 1 else (qp, iqae_rmse(m))
            vd = lambda q: "WIN " if q[2] < best_c else ("LOSS" if q[1] > best_c else "tie "); v, vi = vd(qm), vd(qi); tally["MLAE"][v] += 1; tally["IQAE"][vi] += 1
            res = "" if abs(Wb[4]) < 0.02 else f" res {Wb[4]:+.2f}"
            print(f"{geom:9s} {n:3d} {k:10s} {m:9.2e} | {mc:7.2f}% {cis:7.2f}% ({cf:5s} k {ck:<4g}) | {qp[0]:8.2f}% "
                  f"{W:9.3g} ({Wb[1]:5s} {Wb[2]:5.2f} M {Wb[3]}{res}) {a:9.2e} | "
                  f"{qm[0]:6.2f}% [{qm[1]:5.2f},{qm[2]:5.2f}] {qi[0]:6.2f}% [{qi[1]:5.2f},{qi[2]:5.2f}] | {best_c / qm[0]:6.2f} {v} {best_c / qi[0]:6.2f} {vi}  ({time.perf_counter() - t0:.0f} s)", flush=True)
print(f"\ntally (IS loading when W < 1, vs best tilted event simulation, all rows): {tally}")

"""
Contagion per-query test (Phase 2 hypothesis, Annex A16): random-network earthquake contagion (rare_event.py / boundary3.py,
beta = 1, two random long-range links per country, T = 3 years), the setting with no exact shortcut beyond ~12 countries
and no conditioning shortcut.  Question, as the brief asks it: at equal queries (one oracle call = one simulated path in
superposition), is quantum estimation more accurate than the best classical simulator?

Targets: a1 = P(all n countries exhausted), a2 = P(at least half exhausted).  Truth: exact dense values for n = 6, 8
(rare_event.exact_targets); for n = 10, 12 (all exhausted) the mean of the importance-sampling draws, stated as such.
Classical (per path): crude Monte Carlo, RMSE sqrt((1 - a) / (a N)); cross-entropy importance sampling (CE-IS, the
strongest of our rare-event estimators: splitting needs 2-8x more simulated events, rare_event_split.txt), RMSE
sqrt(relvar / N) with relvar from D = 400,000 draws (cross_entropy then is_estimate, seed 7).
Quantum, emulated at the exact amplitude (no circuit built for contagion):
  (i)  plain amplitude estimation (IQAE, Grinko et al. 2021, as quantum_iqae25.py), 500 repeats;
  (ii) variance-based quantum mean estimation on the CE-IS value x = w 1{hit} / mu (as qme_emulation.py: Montanaro's dyadic
       pieces at exact amplitudes, C = 6.96 per Grover iterate = 2 queries, optimal split, sigma known; all favour
       quantum), with the D draws as the law of x.  Its oracle must also compute the likelihood ratio w along the
       uniformised path: per step a lookup of log(1/theta_i) + log(w_ik / w~_ik) and the jump-rate ratio, and at the end
       exp and a comparison (estimate below, not built).
Budgets: 16,384 and 1,048,576 queries / paths.
Run: python3 contagion_per_query.py > contagion_per_query.txt
"""
import math, time, numpy as np
from rare_event import params, exact_targets, cross_entropy, is_estimate, simulate, hit
src = open("quantum_iqae25.py").read(); exec(src.split('print(f"R = ')[0])                      # iqae, R = 500
qsrc = open("qme_emulation.py").read(); qns = {"math": math, "np": np, "rng": np.random.default_rng(4401), "R": 500, "N0": 64}
exec(qsrc[qsrc.index("def pieces"):qsrc.index('print(f"Q = ')], qns)
qme = qns["qme"]; QR = qns["R"]
BUDGETS, D, C = (16384, 1048576), 400_000, 6.96
rs = np.random.default_rng(7)

def draws(n, target):
    L, W, c = params(n); th, Wt = cross_entropy(n, 1.0, L, W, c, target, rs)
    Y = []
    for b in range(0, D, 50_000):
        X, logLR, ev, _ = simulate(n, 1.0, L, W, c, th, Wt, 50_000, rs); Y.append(np.where(hit(X, target, n), np.exp(logLR), 0.0))
    return np.concatenate(Y)

print(f"random-network contagion, beta = 1, T = 3; relative RMSE %; quantum emulated at the exact amplitude, {R} repeats (IQAE), {QR} (QME)\n")
print(f"{'n':>3s} {'target':6s} {'a':>10s} {'truth':6s} | {'budget':>8s} | {'crude MC':>9s} {'CE-IS':>8s} | {'plain QAE (IQAE)':>17s} {'QME on CE-IS':>13s} | best classical / quantum")
rows = []; PI = {}
for n, target in ((6, "all"), (6, "half"), (8, "all"), (8, "half"), (10, "all"), (12, "all")):
    t0 = time.time(); Y = draws(n, target)
    if n <= 8: a = exact_targets(n, 1.0)[0 if target == "all" else 1]; tr = "exact"
    else: a = float(Y.mean()); tr = "IS"
    x = Y / a; relvar = float((x ** 2).mean() - 1)
    for B in BUDGETS:
        mc = 100 * math.sqrt((1 - a) / (a * B)); ce = 100 * math.sqrt(relvar / B)
        I = np.array([iqae(a, B)[0] for _ in range(R)]); qi = 100 * math.sqrt(np.mean((I / a - 1) ** 2))
        qres = qme(x, C, B); qm = 100 * qres[0]; PI[(n, target)] = (qres[2], math.sqrt(relvar))
        best = min(mc, ce); bq = min(qi, qm)
        rows.append((n, target, B, best / qi, best / qm))
        print(f"{n:3d} {target:6s} {a:10.3e} {tr:6s} | {B:8d} | {mc:8.2f}% {ce:7.2f}% | {qi:16.2f}% {qm:12.2f}% | plain QAE {best / qi:6.3f}x, QME {best / qm:5.2f}x  (CE-IS relvar {relvar:.3g}; {time.time() - t0:.0f} s)", flush=True)
print()
pq = [r[3] for r in rows]; qq = [r[4] for r in rows]
print(f"plain QAE vs best classical: better in {sum(v > 1 for v in pq)} of {len(pq)} (ratio {min(pq):.3g}-{max(pq):.3g}x)")
print(f"QME on CE-IS vs best classical: better in {sum(v > 1 for v in qq)} of {len(qq)} (ratio {min(qq):.2f}-{max(qq):.2f}x)")

# oracle cost of the likelihood ratio, per Grover step, against the plain contagion oracle (qae_resources.oracle_cost)
from qae_resources import oracle_cost
print("\nlikelihood-ratio oracle (construction estimate): per uniformised step a lookup of the step's log-ratio over n x 5 entries")
print("(country x event size or no event; ~5n Toffoli), a b-bit add (b Toffoli); at the end exp by a degree-6 polynomial and")
print("the piece comparisons (~6 b^2 + 4 b Toffoli); compute + uncompute x2; 4 T per Toffoli; b = 32")
WT = {}
for n in (6, 8, 10, 12):
    oc = oracle_cost(n, 1e-10); K = oc["K"]; b = 32
    extra_tof = 2 * (K * (5 * n + b) + 6 * b * b + 4 * b); extra_T = 4 * extra_tof
    print(f"  n {n:2d}: plain T per Grover step {oc['T_iter']:.3g}; extra T per step for w {2 * extra_T:.3g} (A and A^dagger) -> x{(oc['T_iter'] + 2 * extra_T) / oc['T_iter']:.2f}")
    WT[n] = oc["T_iter"] + 2 * extra_T
US = {6: 16.7, 8: 24.7, 10: 39.2, 12: 44.1}                       # CE-IS microseconds per path, one core (rare_event_scale.txt)
print("\nwall-clock to 1% and 10% relative error, P(all exhausted): CE-IS on one core vs QME on CE-IS (queries Q = 2 C sigma Pi / delta,")
print("iterates Q / 2, T per iterate with the likelihood-ratio oracle) at 1e6 and 1e8 logical T gates per second; fault tolerance assumed")
for n in (6, 8, 10, 12):
    Pi, sig = PI[(n, "all")]
    for d in (0.01, 0.1):
        tc = sig ** 2 / d ** 2 * US[n] * 1e-6; Q = 2 * C * sig * Pi / d; tq = {f: Q / 2 * WT[n] / f for f in (1e6, 1e8)}
        print(f"  n {n:2d} delta {d:4.0%}: CE-IS {sig ** 2 / d ** 2:9.3g} paths {tc:9.3g} s | QME {Q:9.3g} queries, {tq[1e6]:9.3g} s at 1e6 T/s, {tq[1e8]:9.3g} s at 1e8 T/s")

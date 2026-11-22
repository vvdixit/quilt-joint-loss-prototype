"""
Emulated variance-based quantum mean estimation (QME) on the conditional value, against conditional Monte Carlo at equal
queries (Annex A16; Phase 2 go/no-go test).  Replaces the back-of-envelope ratio in qme_conditional.py, which counted
queries twice too favourably (our constant C is per Grover iterate; an iterate costs two oracle queries).

Value: x = g(K) w(K) / mu, the conditional-MC draw of cmc_scaling.py (same pools, targets, thresholds; tilt kappa = the one
chosen there).  D = 20,000 draws per cell define the law of x used as truth (empirical mean m, sd sigma).
Estimator (Montanaro 2015, Proc. R. Soc. A 471, bounded-variance algorithm, with optimised effort):
  1. classical rough mean m~ from n0 = 64 draws (counted as queries);
  2. y = (x - m~) / sigma, split into dyadic pieces on each side: [0,1), [1,2), [2,4), ... ;
     piece amplitude a_l = E[|y| 1{piece l}] / 2^l in [0, 1], covering every draw (no truncation bias);
  3. each piece estimated by amplitude estimation with Q_l queries: RMSE = min(s_l / sqrt(Q_l), 2 C s_l / Q_l),
     s_l = sqrt(a_l (1 - a_l)), C = 6.96 per Grover iterate (measured IQAE constant, qae_constant.txt), the min letting a
     piece fall back to classical sampling when that is better (favours quantum);
  4. queries split Q_l proportional to (2^l s_l)^(2/3) (optimal for the summed variance; favours quantum);
  5. sigma taken as known exactly (Montanaro needs an upper bound; favours quantum).
RMSE over R = 500 replicates (m~ redrawn; piece estimates Gaussian with the RMSE above, clipped to [0, 1]).
Closed form ignoring step 1: QME RMSE = 2 C sigma Pi / Q with piece overhead Pi = (sum (2^l s_l)^(2/3))^(3/2); conditional MC
RMSE = sigma / sqrt(Q); break-even Q* = (2 C Pi)^2 queries.
Not covered: the oracle must compute g(K) reversibly at every query (cost: qme_oracle_cost.py); no circuit is built.
Run: python3 qme_emulation.py > qme_emulation.txt
"""
import math, re, time, numpy as np
src = open("two_peril_scaling.py").read(); exec(src.split('print("n = 2 check')[0])
from chain_order import reorder
N, D, R, N0 = 16384, 20000, 500, 64
CS = {"C = 6.96 (measured IQAE)": 6.96, "C = pi (ideal)": math.pi}
rng = np.random.default_rng(4401)

kap = {}
for l in open("cmc_scaling.txt"):
    m = re.match(r"^(regional|all-pairs)\s+(\d+)\s+(\S+).*\(k ([\d.]+)\s*\)", l)
    if m: kap[(m[1], int(m[2]), m[3])] = float(m[4])

def draws(P, v, mu, kp):
    n = P.n; T = P.t
    sv = [np.array(P.region_vectors(i)) for i in range(n)]
    inc = [[e for e, (S, m) in enumerate(P.shocks) if i in S] for i in range(n)]
    lam = np.array([m * T for S, m in P.shocks])
    K = rng.poisson(lam * kp, size=(D, len(lam)))
    logw = -np.log(kp) * K.sum(1) + (kp - 1) * lam.sum()
    x = np.zeros(D)
    for d in range(D):
        pmf = np.ones(1)
        for i in range(n):
            Ki = min(int(K[d, inc[i]].sum()), P.caps[i]); u = P.unit[i]
            site = np.zeros(P.caps[i] * u + 1); site[::u] = sv[i][Ki]; pmf = np.convolve(pmf, site)
        x[d] = pmf[v + 1:].sum()
    return x * np.exp(logw) / mu

def pieces(y):
    out = []
    for sgn in (1, -1):
        z = np.maximum(sgn * y, 0); top = max(z.max(), 1e-300); L = max(0, math.ceil(math.log2(top)) if top > 1 else 0)
        for l in range(L + 1):
            lo, hi = (0.0, 1.0) if l == 0 else (2.0 ** (l - 1), 2.0 ** l)
            msk = (z >= lo) & (z < hi) if l < L else (z >= lo)
            a = (z * msk).mean() / 2 ** l
            if a > 0: out.append((sgn, l, min(a, 1.0)))
    return out

def qme(x, C, Q):
    m, sig = x.mean(), x.std()
    p0 = pieces((x - m) / sig)
    Pi = sum((2 ** l * math.sqrt(a * (1 - a))) ** (2 / 3) for _, l, a in p0) ** 1.5
    errs = []
    for r in range(R):
        mt = rng.choice(x, N0).mean(); pc = pieces((x - mt) / sig); Qr = Q - N0
        wts = np.array([(2 ** l * math.sqrt(a * (1 - a))) ** (2 / 3) for _, l, a in pc]); Ql = np.maximum(Qr * wts / wts.sum(), 1)
        est = mt
        for (sgn, l, a), q in zip(pc, Ql):
            s = math.sqrt(a * (1 - a)); e = min(s / math.sqrt(q), 2 * C * s / q)
            est += sgn * sig * 2 ** l * min(max(a + e * rng.standard_normal(), 0), 1)
        errs.append(est - m)
    return math.sqrt(np.mean(np.square(errs))) / m, sig, Pi, len(p0)

print(f"Q = {N} queries; truth = law of {D} conditional draws; {R} replicates; relative RMSE %\n")
hdr = f"{'sharing':9s} {'n':>3s} {'target':9s} | {'sigma':>6s} {'pieces':>6s} {'overhead':>8s} | {'cond. MC':>8s}"
for k in CS: hdr += f" | QME {k:<26s} ratio  break-even Q*"
print(hdr)
tally = {k: {"QME better": 0, "CMC better": 0} for k in CS}; ratios = {k: [] for k in CS}
for geom, ns in (("regional", (2, 5, 10, 20, 50, 100)), ("all-pairs", (4, 6, 8))):
    for n in ns:
        t0 = time.perf_counter(); P = pool(n, geom); reorder(P)
        p, w, info = tw_alloc(P, order="minfill", chunk="auto"); F = np.cumsum(p)
        for tgt, al in (("VaR99.5", 0.995), ("VaR99.95", 0.9995)):
            v = int(np.argmax(F >= al)); mu = float(p[v + 1:].sum())
            x = draws(P, v, mu, kap[(geom, n, tgt)]); cm = 100 * x.std() / x.mean() / math.sqrt(N)
            line = None
            for k, C in CS.items():
                e, sig, Pi, npc = qme(x, C, N); e *= 100
                if line is None: line = f"{geom:9s} {n:3d} {tgt:9s} | {sig:6.2f} {npc:6d} {Pi:8.2f} | {cm:7.2f}%"
                line += f" | {e:7.2f}% {'':19s} {cm / e:5.2f}x {(2 * C * Pi) ** 2:12.3g}"
                tally[k]["QME better" if e < cm else "CMC better"] += 1; ratios[k].append(cm / e)
            print(line + f"   ({time.perf_counter() - t0:.0f} s)", flush=True)
print()
for k in CS:
    r = np.array(ratios[k])
    print(f"{k}: QME / cond. MC accuracy ratio (>1 = quantum better) median {np.median(r):.2f}x, range {r.min():.2f}-{r.max():.2f}x; {tally[k]}")
print("old back-of-envelope (qme_conditional.py, queries counted as iterates): 18x; corrected for 2 queries per iterate: 9x before piece overhead")

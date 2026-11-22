"""
Quantum resource scaling with the number of countries: the brief's two-peril model (two_peril_scaling.py pools) loaded by
its own structure instead of the joint distribution.

Loader (structure-based): by Lemma 2 every shared-event type e enters only through its capped count k_e in {0..c_e},
independent across types, so the counts are loaded as a PRODUCT of small registers (b_e = ceil(log2(c_e + 1)) qubits each,
a rotation tree of 2^b_e - 1 Ry, at most 2^b_e - 2 CX).  For each site (country-peril unit, cap c_i, w_i bits) a
saturating adder accumulates K_i = min(sum_{e hits i} k_e, c_i); a uniformly controlled Ry tree then prepares the site's
level from its exact conditional law v_i(K_i) (own events and severities included), a (c_i + 1)-way multiplexed rotation tree.
Payouts are added into a loss register (b_L = ceil(log2 h) bits; unit 7 = three shifted adds, unit 4 = one) and a comparator
flags L > threshold.  Grover iterate = 2 x (loader + compute) + reflection about zero.
Cost model (construction estimate, not transpiled): Cuccaro ripple-carry add of b bits 2b Toffoli; saturating add of b_e
into w bits 4 max(w, b_e) Toffoli plus one kept flag qubit; comparator 2 b_L Toffoli; reflection 2N Toffoli on N qubits;
Toffoli = 4 T (Gidney 2018); rotation = 1.15 log2(1/eps) + 9.2 T (Bocharov, Roetteler & Svore 2015) with eps = 1e-10.
Target for timing: P(L > VaR_99.5), a = 0.005, to 1% relative error: C / (delta sqrt a) Grover iterates with C = 6.96, the
measured constant of our best estimator (IQAE; ideal pi, qae_constant.txt).  Importance-sampling column: plain time divided by
the measured variance gain of the best tilted event simulation on the same pool and target (qae_scaling_per_query.txt; all-pairs 16 and
100 use the 8-country gain); same cost per draw as plain simulation assumed.
The all-pairs 'exact pass' entries are from two_peril_scaling.txt (8 countries) or the dry-run table size; the all-pairs test
pool (two alternating types, one pair rate) is symmetric and could be lumped exactly, pools with distinct rates cannot.
Plain Monte Carlo: measured cost per draw of a vectorised event simulator of the same pool that samples only the events
that occur (checked against the exact E[L]),
(1 - a) / (delta^2 a) draws.  Break-even a* where QAE time = Monte Carlo time: a* = (t_draw R / (C T_it delta))^2.
Run: python3 quantum_scaling.py > quantum_scaling.txt
"""
import math, time, numpy as np
src = open("two_peril_scaling.py").read(); exec(src.split('print("n = 2 check')[0])
EPS, DELTA, A_T = 1e-10, 0.01, 0.005
C_QAE = 6.96        # measured cost constant of our best estimator (qae_constant.txt; ideal pi)
import re as _re
def _is_gains():   # measured variance gain of the best tilted event simulation over plain simulation, P(L > VaR99.5), qae_scaling_per_query.txt
    g = {}
    for l in open("qae_scaling_per_query.txt"):
        if _re.match(r"^(regional|all-pairs)\s+\d+ VaR99.5 ", l):
            t = l.split("|"); geom, n = t[0].split()[:2]; mc, tis = _re.findall(r"([\d.]+)%", t[1])[:2]; g[(geom, int(n))] = (float(mc) / float(tis)) ** 2
    return g
IS_GAINS = _is_gains()
def IS_GAIN_FOR(geom, n):   # beyond the measured sizes (all-pairs 16, 100): the largest measured size of that geometry
    ks = [k for k in IS_GAINS if k[0] == geom]; return IS_GAINS.get((geom, n), IS_GAINS[max(ks, key=lambda k: k[1])])
T_ROT = 1.15 * math.log2(1 / EPS) + 9.2
bits = lambda c: max(1, math.ceil(math.log2(c + 1)))

def resources(P):
    n_sites = P.n; caps = P.caps; Q = TOF = ROT = CX = 0
    hit = [[] for _ in range(n_sites)]
    for S, mu in P.shocks:
        ce = max(caps[i] for i in S); b = bits(ce); Q += b; ROT += 2 ** b - 1; CX += 2 ** b - 2
        for i in S: hit[i].append(b)
    h = 1 + sum(c * u for c, u in zip(caps, P.unit)); bL = bits(h - 1)
    for i in range(n_sites):
        w = bits(caps[i]); Q += 2 * w
        for b in hit[i]: TOF += 4 * max(w, b); Q += 1                     # saturating add, kept flag
        ROT += (caps[i] + 1) * (2 ** w - 1); CX += 2 ** (2 * w)           # level prep from v_i(K_i)
        adds = bin(P.unit[i]).count("1"); TOF += adds * 2 * bL            # payout into the loss register
    Q += bL + 2; TOF += 2 * bL                                            # loss register, carry, flag; comparator
    comp_tof, comp_rot = TOF, ROT
    it_tof = 2 * 2 * comp_tof + 2 * Q; it_rot = 2 * comp_rot                 # A and A-dagger each compute + uncompute; reflection
    T_it = 4 * it_tof + T_ROT * it_rot
    return dict(qubits=Q, tof=it_tof, rot=it_rot, T=T_it, shocks=len(P.shocks), bL=bL)

def simulate(P, B, rng):
    """vectorised plain event simulation of the pool's three-year loss (B draws).  Samples only the shared events that
    occur: the number of events per draw is Poisson(sum of rates x T) and each event's type is drawn by its rate, so the
    cost grows with the events that happen, not with the number of event types (a fair, engineered baseline)."""
    import scipy.sparse as sp
    T = P.t; m = len(P.shocks); n = P.n
    rows, cols = [], []
    for e, (S, mu) in enumerate(P.shocks): rows += [e] * len(S); cols += list(S)
    inc = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, n))
    mus = np.array([mu for S, mu in P.shocks]) * T; Lam = mus.sum()
    N = rng.poisson(Lam, size=B); tot = int(N.sum())
    types = rng.choice(m, size=tot, p=mus / Lam); draw = np.repeat(np.arange(B), N)
    C = sp.csr_matrix((np.ones(tot), (draw, types)), shape=(B, m))
    ev = np.asarray((C @ inc).todense()).astype(np.int64) + rng.poisson(np.array(P.own) * T, size=(B, n))
    steps = np.zeros((B, n), np.int64)
    sizes = np.array([len(s) for s in P.sev]); caps = np.array(P.caps)
    for size in np.unique(sizes):
        cols_i = np.where(sizes == size)[0]
        if size == 1: steps[:, cols_i] = ev[:, cols_i]; continue
        sub = ev[:, cols_i]; tot_i = int(sub.sum())
        if tot_i == 0: continue
        cum = np.cumsum(np.stack([P.sev[i] / P.sev[i].sum() for i in cols_i]), axis=1)    # per-site severity cdf
        site = np.repeat(np.tile(np.arange(len(cols_i)), B), sub.ravel()); dr = np.repeat(np.repeat(np.arange(B), len(cols_i)), sub.ravel())
        d = 1 + (rng.random(tot_i)[:, None] > cum[site]).sum(1)
        np.add.at(steps, (dr, cols_i[site]), d)
    lev = np.minimum(steps, caps); return lev @ np.array(P.unit) * 2.5

rng = np.random.default_rng(7)
print(f"{'sharing':10s} {'n':>4s} {'event types':>11s} {'logical qubits':>14s} {'Toffoli/iter':>13s} {'rotations/iter':>15s} {'T/iter':>9s} "
      f"{'QAE 1e6 T/s':>12s} {'QAE 1e8 T/s':>12s} {'MC draw us':>10s} {'MC time':>9s} {'IS time':>9s} {'a* 1e6':>8s} {'a* 1e8':>8s} {'a*IS 1e8':>8s}  exact")
exact_regional = {}
for line in open("two_peril_scaling.txt"):
    parts = line.split()
    if len(parts) > 6 and parts[0].isdigit() and parts[3].startswith("1e"): exact_regional[int(parts[0])] = float(parts[5])
for geom, ns in (("regional", (2, 5, 10, 20, 50, 100)), ("all-pairs", (2, 4, 8, 16, 32, 100))):
    for n in ns:
        P = pool(n, geom); r = resources(P)
        its = C_QAE / (DELTA * math.sqrt(A_T)); tq6, tq8 = its * r["T"] / 1e6, its * r["T"] / 1e8
        B = 50000; t0 = time.perf_counter(); L = simulate(P, B, rng); td = (time.perf_counter() - t0) / B
        draws = (1 - A_T) / (DELTA ** 2 * A_T); tmc = draws * td
        a6 = (td * 1e6 / (C_QAE * r["T"] * DELTA)) ** 2; a8 = (td * 1e8 / (C_QAE * r["T"] * DELTA)) ** 2; IS_GAIN = IS_GAIN_FOR(geom, n); a8is = a8 / IS_GAIN ** 2
        ex = f"{exact_regional[n]:.2f} s" if geom == "regional" and n in exact_regional else ("12 s" if n == 8 else ("< 0.1 s" if n <= 4 else "out of reach (> 2^24 states)"))
        print(f"{geom:10s} {n:4d} {r['shocks']:11d} {r['qubits']:14d} {r['tof']:13.3g} {r['rot']:15.3g} {r['T']:9.3g} {tq6:10.0f} s {tq8:10.1f} s {td * 1e6:10.2f} {tmc:7.1f} s {tmc / IS_GAIN:7.2f} s {a6:8.0e} {a8:8.0e} {a8is:8.0e}  {ex}  (sim E[L] {L.mean():.1f}m)", flush=True)

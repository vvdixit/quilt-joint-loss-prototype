"""
Paper II, Section 3.2: what plain quantum amplitude estimation (QAE) would cost on three real pools, against exact
elimination and plain simulation on one laptop core.

Run:  .venv/bin/python3 -I qae_real.py data/usgs/usgs_centralasia_M5_1973_2025.csv \
          data/india/geoBoundaries-IND-ADM1_simplified.geojson            (both files are untrusted data)

Pools.  (1) The ADB two-country bond in the brief's annual model (100 annual states, three annual draws).
(2) The six-country Central Asian event-set pool of Paper I, Section 4.8 (exact event set: one fatal shock type per
distinct country step vector, point-mass severities, 50,000-year catalogue, seed 7).  (3) India's 36 states with one
neighbourhood shock per state, caps of 4 (Paper I, Section 4.3).  Targets to 1% relative error: the tail probabilities
the pools are priced on, P(>= k exhausted), TVaR99.5 and every region's TVaR allocation.

Oracle A (generous to the quantum side).  It prepares square-root amplitudes of the model's own independent inputs by
rotation trees (2^q - 1 rotations on q qubits; Grover & Rudolph 2002) and computes the payoff reversibly:
  ADB: three annual states (7 qubits each); per year, a lookup of the state's four payout components by unary iteration
     over 128 entries (128 ANDs; Babbush et al. 2018) and saturating adds into the two 3-bit EQ levels and the two rain
     flags (2 x 20 + 2 ANDs).
  Event set: each country's own-event level (5 values, 3 qubits, 7 rotations) and each shock type's capped count
     (5 values, Paper I Lemma 2, 7 rotations); per incidence (e, i), a lookup of min(k_e v_ei, c) by unary iteration
     over 8 entries (8 ANDs) and a saturating 3-bit add (20 ANDs).
  India (every shock moves a region by the region's own severity law): each shock type's capped count (7 rotations);
     per incidence a saturating add of k_e into the region's capped shock total K_i (20 ANDs); then the region's level
     given K_i by a state preparation controlled on K_i (5 x 7 rotations; Paper I Proposition 1, own events folded in).
  Loss L = sum of levels by ripple-carry adds (b - 1 ANDs per b-bit add; Gidney 2018); exhausted flags (2 ANDs per
     region) and their count; comparators (b ANDs).  E[X_i 1{L >= v}] and E[(L - v)^+] are encoded without rotation
     bias by comparing with a uniform register (b ANDs).
  Gate costs: AND = 4 T with measurement-based uncomputation (Gidney 2018); a rotation to precision eps costs
  1.15 log2(1/eps) + 9.2 T in expectation (repeat-until-success synthesis; Bocharov, Roetteler & Svore 2015), with
  eps = delta * a / (2 x rotations).  Grover iterate = A, A^dagger and a reflection (8 T per qubit).  Query count of
  ideal QAE, M = pi / (delta sqrt(a)); no confidence boosting.  VaR by bisection over the loss lattice: ceil(log2 h)
  estimates of P(L >= s) at a = 1 - alpha to 10%.  Logical T throughput F = 1e5, 1e6, 1e8 T gates per second.
Classical: exact elimination (all targets in one run, time measured), and plain simulation with N = relvar / delta^2
terms, relvar the per-term relative variance (exact for the ADB targets, from 2e6 terms otherwise), at the measured
time per term.  Break-even: simulation needs about 1/(a delta^2) terms and QAE pi/(delta sqrt a) iterates, so QAE
is faster on one target only for a < (t_term F / (pi delta T_iter))^2.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

DELTA, ALPHA, FS = 0.01, 0.995, (1e5, 1e6, 1e8)
T_AND = 4.0

def t_rot(eps): return 1.15 * math.log2(1 / eps) + 9.2

def qae_cost(ands, rots, qubits, a, delta=DELTA):
    """T gates per Grover iterate and iterates for relative error delta on amplitude a."""
    eps = delta * a / (2 * max(rots, 1)); TA = T_AND * ands + t_rot(eps) * rots
    return dict(T_iter=2 * TA + 8 * qubits, M=math.pi / (delta * math.sqrt(a)), qubits=qubits)

def fmt_t(s):
    for unit, d in (("yr", 3.156e7), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if s >= d: return f"{s / d:.3g} {unit}"
    return f"{s * 1e9:.3g} ns"

def report(name, rows, t_exact, us_term, extra=""):
    """rows: (target, a for QAE, relvar for simulation, (ands, rots, qubits), runs of QAE[, relative error]).  One
    simulation run serves every target, so its total is the largest; QAE needs one run per target, so its total is the sum."""
    print(f"\n{name}: exact elimination of every target below in {fmt_t(t_exact)}; plain simulation {us_term:.2f} us per term{extra}")
    print(f"  {'target':34s} {'a':>9s} | {'qubits':>6s} {'T/iterate':>9s} {'iterates':>9s} | {'QAE 1e5 T/s':>11s} {'1e6 T/s':>9s} {'1e8 T/s':>9s} | "
          f"{'simulation terms':>16s} {'time':>9s}")
    tot = {f: 0.0 for f in FS}; tot_sim = 0.0
    for row in rows:
        tgt, a, relvar, (ands, rots, qubits), runs = row[:5]; d = row[5] if len(row) > 5 else DELTA
        c = qae_cost(ands, rots, qubits, a, d); tq = {f: runs * c["M"] * c["T_iter"] / f for f in FS}
        N = relvar / d ** 2; ts = N * us_term * 1e-6
        for f in FS: tot[f] += tq[f]
        tot_sim = max(tot_sim, ts)
        print(f"  {tgt:34s} {a:9.2e} | {c['qubits']:6d} {c['T_iter']:9.2e} {runs * c['M']:9.2e} | {fmt_t(tq[1e5]):>11s} {fmt_t(tq[1e6]):>9s} "
              f"{fmt_t(tq[1e8]):>9s} | {N:16.2e} {fmt_t(ts):>9s}")
    T0 = qae_cost(*rows[0][3], rows[0][1])["T_iter"]                           # break-even: sim time = QAE time on one target
    print("  plain QAE beats plain simulation on a single target only below a = "
          + ", ".join(f"{(us_term * 1e-6 * f / (math.pi * DELTA * T0)) ** 2:.0e} at {f:.0e} T/s" for f in FS))
    print(f"  {'all of the above':34s} {'':9s} | {'':6s} {'':9s} {'':9s} | {fmt_t(tot[1e5]):>11s} {fmt_t(tot[1e6]):>9s} {fmt_t(tot[1e8]):>9s} | "
          f"{'one run, all':>16s} {fmt_t(tot_sim):>9s}   (exact {fmt_t(t_exact)})")

def tail_parts(p, alpha=ALPHA):
    F = np.cumsum(p); v = int(np.searchsorted(F, alpha)); return v, F

# ------------------------------------------------------------------------------------------------ 1. ADB bond
def adb():
    from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, losses, PathSampler, PRINCIPAL
    sc = SCENARIOS["adb-base"]; t0 = time.process_time()
    for _ in range(5): term = term_distribution(annual_state_distribution(sc)); est = targets_from_distribution(term, sc)
    t_ex = (time.process_time() - t0) / 5
    L1, L2 = losses(sc); L = L1 + L2; Lmax = L.max()
    S = PathSampler(sc, seed=1); t0 = time.process_time(); S.monte_carlo(1_000_000); us = (time.process_time() - t0)   # s per 1e6 = us per path
    ands = 3 * (128 + 2 * 20 + 2) + 2 * 8 + 8 + 6; rots = 3 * 127; qubits = 3 * 7 + 3 + 3 + 1 + 1 + 8 + 8 + 4
    def rv_ind(a): return (1 - a) / a
    EL = (term * L).sum(); vL = (term * L ** 2).sum() - EL ** 2; Ex = (term * np.maximum(L - PRINCIPAL, 0)).sum()
    vx = (term * np.maximum(L - PRINCIPAL, 0) ** 2).sum() - Ex ** 2
    rows = [("E[L]", EL / Lmax, vL / EL ** 2, (ands, rots, qubits), 1),
            ("P(both pay)", est[1], rv_ind(est[1]), (ands, rots, qubits), 1),
            ("P(L > USD 80m)", est[2], rv_ind(est[2]), (ands, rots, qubits), 1),
            ("E[(L - 80m)+]", Ex / (Lmax - PRINCIPAL), vx / Ex ** 2, (ands, rots, qubits), 1),
            ("P(both exhausted)", est[4], rv_ind(est[4]), (ands, rots, qubits), 1)]
    report("ADB two-country bond (adb-base), the brief's five targets", rows, t_ex, us)

# ------------------------------------------------------------------------------------------------ 2. event set
def event_set_pool(csv):
    from usgs_fit import load, smax, steps, annual
    from event_set import Catalogue, pools, simulate, p_exhausted, CAP, STEP
    from complexity import tw_alloc
    from hetero_benchmark import tail_measures
    ev = load(csv); t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(smax(ev), t))[:, [3, 4]].astype(bool).mean() - 0.039))
    cat = Catalogue(ev); vecs, rates = cat.elt(t1); A = pools(vecs, rates)[0]; n = A.n
    t0 = time.process_time(); p, w, info = tw_alloc(A, order="minfill", chunk="auto"); p2 = p_exhausted(A, 2); t_ex = time.process_time() - t0
    v, tv, alloc = tail_measures(p, w); h = len(p)
    rng = np.random.default_rng(5); N = 2_000_000; t0 = time.process_time(); X = simulate(vecs, rates, 3.0, N, rng); L = X.sum(1)
    us = (time.process_time() - t0) / N * 1e6
    inc = sum(len(s["S"]) for s in A.shocks); m = len(A.shocks)
    bL = math.ceil(math.log2(h)); base_ands = inc * (8 + 20) + n * (bL - 1); rots = 7 * (n + m)
    qubits = 3 * (n + m) + 3 * n + bL + 3 + 2 * bL + 1
    exh = (X == CAP); E2 = (exh.sum(1) >= 2)
    tl = np.maximum(L - v, 0); Ex = tl.mean()
    rows = [(f"P(>= 2 exhausted)", p2, (1 - p2) / p2, (base_ands + 3 * n + 3, rots, qubits), 1),
            (f"VaR99.5 (bisection, {math.ceil(math.log2(h))} steps to 10%)", 1 - ALPHA, ALPHA / (1 - ALPHA),
             (base_ands + bL, rots, qubits), math.ceil(math.log2(h)), 0.1),
            ("TVaR99.5 tail E[(L - VaR)+]", Ex / (h - 1 - v), tl.var() / Ex ** 2, (base_ands + 3 * bL, rots, qubits), 1)]
    for i in range(n):
        y = X[:, i] * (L >= v); rows.append((f"allocation, country {i + 1}", y.mean() / CAP, y.var() / y.mean() ** 2, (base_ands + bL + 3, rots, qubits), 1))
    extra = (f"\n  {m} shock types, {inc} incidences, width {info['width']:.1f} bits; TVaR {tv * STEP:.1f}m, P(>=2 exhausted) {p2:.2e}; "
             f"simulation P(>=2 exhausted) {E2.mean():.2e}")
    report("Central Asian event-set pool (six countries, exact event set), all allocations", rows, t_ex, us, extra)
    return rows

# ------------------------------------------------------------------------------------------------ 3. India
def india(geo):
    from india_adjacency import load as gload, adjacency
    from india_pool import families, pool
    from complexity import tw_solve
    units = gload(geo); n = len(units); edges = list(adjacency(units).keys()); P = pool(n, families(n, edges)["neighbourhood"], 0.05)
    t0 = time.process_time(); c, info = tw_solve(P, "count", kcap=10, order="minfill"); t_ex = time.process_time() - t0
    a = {k: float(c[k:].sum()) for k in (3, 6, 10)}
    # plain simulation: shock counts, capped totals K_i, region level drawn from A_i M_i^K e_0 (exact given the counts)
    V = np.array([np.array(P.region_vectors(i)) for i in range(n)])          # [i, K, x]
    cdf = np.cumsum(V, axis=2); rng = np.random.default_rng(6); N = 1_000_000; t0 = time.process_time(); cnt = []
    for _ in range(N // 50_000):                                               # chunks keep the [terms, states, levels] array small
        K = np.zeros((50_000, n), int)
        for S, mu in P.shocks:
            k = rng.poisson(mu * P.t, 50_000)
            for i in S: K[:, i] += k
        K = np.minimum(K, 4); U = rng.random((50_000, n))
        X = (U[:, :, None] > cdf[np.arange(n)[None, :], K]).sum(2); cnt.append((X == 4).sum(1))
    cnt = np.concatenate(cnt); us = (time.process_time() - t0) / N * 1e6
    inc = sum(len(S) for S, _ in P.shocks); m = len(P.shocks); bC = 6
    ands = inc * 20 + 2 * n + n * (bC - 1) + bC; rots = 7 * m + 35 * n; qubits = 3 * m + 3 * n + 3 * n + bC + 1 + bC
    rows = [(f"P(>= {k} exhausted)", a[k], (1 - a[k]) / a[k], (ands, rots, qubits), 1) for k in (3, 6, 10)]
    extra = (f"\n  {m} shock types, {inc} incidences, width {info['width']:.1f} bits; simulation check P(>=3) {(cnt >= 3).mean():.4f} "
             f"(exact {a[3]:.4f}), P(>=6) {(cnt >= 6).mean():.2e} (exact {a[6]:.2e})")
    report("India, 36 states, neighbourhood shocks, caps 4: counts of exhausted states", rows, t_ex, us, extra)

if __name__ == "__main__":
    print(f"Plain QAE against exact elimination and plain simulation, relative error {DELTA:.0%}, three-year term; "
          "QAE times are T gates / logical T throughput, with no error-correction overhead beyond the T count")
    adb()
    event_set_pool(sys.argv[1])
    india(sys.argv[2])

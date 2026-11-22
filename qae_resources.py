"""
Paper 2: fault-tolerant cost of QAE on random-network contagion, against classical rare-event simulation.

Oracle A prepares sum_paths sqrt(P(path)) |path>|1[all exhausted]> for the uniformised contagion chain with K steps
(K = ceil(1.8 n + 3): from dense truncation tests, 1% error at n = 4, 6, 8 needs K = 9, 13, 16).  Per step:
  (a) choose country i with static probability L_i (1 + beta deg_i) / Lam: amplitude tree on ceil(log2 n) qubits,
      n rotations;
  (b) read i's state by unary iteration (Babbush et al. 2018): damage flags of all countries (2 ANDs each), copy
      i's two linked flags and its exhausted flag under the iteration (about 8n ANDs in all);
  (c) accept with probability (1 + beta m) / (1 + beta deg_i), m = damaged links, 0 if exhausted: 6 rotations;
  (d) event size from the country type's mix: 6 rotations;
  (e) saturating add of the size to i's 3-bit level, overflow kept for reversibility: about 20 ANDs per country
      under a second unary iteration (about 21n ANDs).
Final indicator: 3n ANDs.  A Grover iterate uses A and its inverse.
Gate costs: AND = 4 T with measurement-based uncomputation (Gidney 2018); rotation at precision eps =
1.15 log2(1/eps) + 9.2 T in expectation (repeat-until-success synthesis, Bocharov, Roetteler & Svore 2015),
eps = delta * a / (2 x number of rotations).
Query counts, generous to the quantum side: ideal QAE, M = pi / (delta sqrt(a)) iterates; QAE on the
importance-sampling estimator, M = pi sqrt(1 + relvar) / delta, with the oracle cost NOT increased for
computing likelihood ratios.  Logical T throughput F (T gates per second): 1e5 (roughly the factory budget of
Gidney & Ekera 2021), 1e8 (very optimistic).  Classical: measured microseconds per path, one core.
"""
import math, re, sys

def oracle_cost(n, a, delta=0.1):
    K = math.ceil(1.8 * n + 3); qu = max(1, math.ceil(math.log2(n)))
    ands_step = 8 * n + 21 * n + 2 * (n - 1); rots_step = n + 12
    ands = K * ands_step + 3 * n; rots = K * rots_step
    eps = delta * a / (2 * rots); t_rot = 1.15 * math.log2(1 / eps) + 9.2
    T_A = 4 * ands + t_rot * rots
    qubits = 3 * n + K * (qu + 1 + 2 + 3) + (n + 10) + 1
    return dict(K=K, T_A=T_A, T_iter=2 * T_A + 8 * qubits, qubits=qubits, t_rot=t_rot)

def compare(n, a, relvar, us_path, delta=0.1, F=(1e5, 1e8)):
    oc = oracle_cost(n, a, delta)
    M_plain = math.pi / (delta * math.sqrt(a)); M_is = math.pi * math.sqrt(1 + relvar) / delta
    N_mc = (1 - a) / (a * delta ** 2); N_is = relvar / delta ** 2
    out = dict(n=n, a=a, relvar=relvar, **oc, M_plain=M_plain, M_is=M_is, N_mc=N_mc, N_is=N_is,
               t_mc=N_mc * us_path * 1e-6, t_is=N_is * us_path * 1e-6)
    for f in F:
        out[f"tq_plain_{f:.0e}"] = M_plain * oc["T_iter"] / f; out[f"tq_is_{f:.0e}"] = M_is * oc["T_iter"] / f
    out["F_breakeven_vs_IS"] = M_is * oc["T_iter"] / out["t_is"]          # T/s needed for QAE+IS to match classical IS
    return out

def fmt_t(s):
    for unit, d in (("yr", 3.156e7), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if s >= d: return f"{s/d:.3g} {unit}"
    return f"{s*1e9:.3g} ns"

if __name__ == "__main__":
    rows = []
    for line in open(sys.argv[1] if len(sys.argv) > 1 else "rare_event_scale.txt"):
        m = re.match(r"\s*(\d+)\s+([\d.e+-]+)\s+([\d.]+)%\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m: rows.append((int(m.group(1)), float(m.group(2)), float(m.group(4)), float(m.group(7))))
    print("QAE vs classical for P(all n exhausted), random-network contagion, beta = 1, 10% relative precision")
    print(f"{'n':>3s} {'a':>9s} {'IS relvar':>9s} | {'K':>3s} {'qubits':>6s} {'T per iterate':>13s} | {'crude MC':>9s} {'IS (1 core)':>11s} | "
          f"{'QAE @1e5 T/s':>12s} {'QAE+IS @1e5':>11s} {'QAE+IS @1e8':>11s} | {'T/s for QAE+IS = IS':>19s}")
    for n, a, rv, us in rows:
        r = compare(n, a, rv, us)
        print(f"{n:3d} {a:9.2e} {rv:9.2e} | {r['K']:3d} {r['qubits']:6d} {r['T_iter']:13.2e} | {fmt_t(r['t_mc']):>9s} {fmt_t(r['t_is']):>11s} | "
              f"{fmt_t(r['tq_plain_1e+05']):>12s} {fmt_t(r['tq_is_1e+05']):>11s} {fmt_t(r['tq_is_1e+08']):>11s} | {r['F_breakeven_vs_IS']:19.2e}")

def crossover(scale_file="rare_event_scale.txt", nmax_fit=12, delta=0.1):
    """fit log relvar(n) and us/path(n) on the reliable IS rows (n <= nmax_fit), extrapolate, find crossovers."""
    import numpy as np
    rows = []
    for line in open(scale_file):
        m = re.match(r"\s*(\d+)\s+([\d.e+-]+)\s+([\d.]+)%\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and int(m.group(1)) <= nmax_fit: rows.append((int(m.group(1)), float(m.group(2)), float(m.group(4)), float(m.group(7))))
    n = np.array([r[0] for r in rows], float); la = np.log([r[1] for r in rows]); lr = np.log([r[2] for r in rows]); us = np.array([r[3] for r in rows])
    fa, fr, fu = np.polyfit(n, la, 1), np.polyfit(n, lr, 1), np.polyfit(n, us, 1)
    print(f"\nfits on n = {int(n.min())}..{int(n.max())}: ln a = {fa[1]:.2f} {fa[0]:+.3f} n;  ln relvar_IS = {fr[1]:.2f} {fr[0]:+.3f} n "
          f"(x{math.exp(fr[0]):.2f} per country);  us/path = {fu[1]:.1f} {fu[0]:+.2f} n")
    print(f"{'n':>3s} {'a':>9s} {'relvar':>9s} | {'IS 1 core':>10s} {'IS 1000 cores':>13s} | {'QAE plain 1e8':>13s} | "
          f"{'QAE+IS 1e5':>10s} {'QAE+IS 1e6':>10s} {'QAE+IS 1e8':>10s}")
    first = {}
    for N in list(range(6, 17, 2)) + [20, 25, 30, 35, 40, 50, 60, 70, 80]:
        a = math.exp(np.polyval(fa, N)); rv = math.exp(np.polyval(fr, N)); up = np.polyval(fu, N)
        oc = oracle_cost(N, a, delta)
        t_is = rv / delta ** 2 * up * 1e-6; t_is_k = t_is / 1000
        Mp = math.pi / (delta * math.sqrt(a)); Mi = math.pi * math.sqrt(1 + rv) / delta
        tq = {f: Mi * oc["T_iter"] / f for f in (1e5, 1e6, 1e8)}; tqp = Mp * oc["T_iter"] / 1e8
        tag = "" if N <= nmax_fit else "  (extrapolated)"
        print(f"{N:3d} {a:9.1e} {rv:9.1e} | {fmt_t(t_is):>10s} {fmt_t(t_is_k):>13s} | {fmt_t(tqp):>13s} | "
              f"{fmt_t(tq[1e5]):>10s} {fmt_t(tq[1e6]):>10s} {fmt_t(tq[1e8]):>10s}{tag}")
        for f in (1e5, 1e6, 1e8):
            for cores, tc in ((1, t_is), (1000, t_is_k)):
                if (f, cores) not in first and tq[f] < tc: first[(f, cores)] = (N, tc)
    print("\nfirst n at which QAE on the importance-sampling estimator is faster than classical importance sampling:")
    for f in (1e5, 1e6, 1e8):
        for cores in (1, 1000):
            v = first.get((f, cores))
            print(f"  {f:.0e} logical T/s vs {cores:4d} classical cores: " + (f"n = {v[0]} (both take ~{fmt_t(v[1])})" if v else "not within n <= 80"))
    print("plain QAE (no importance sampling) is never faster: its query count grows as a^(-1/2), faster than relvar_IS.")

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "crossover":
    crossover(sys.argv[1])

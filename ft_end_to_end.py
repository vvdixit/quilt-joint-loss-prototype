"""
End-to-end fault-tolerant estimate for the ADB bond (plain QAE, the circuit of qae_real.py), one consistent machine per
logical T rate.  Replaces the separate pieces of Table 7 / physical_qubits.txt, which (i) used the ideal constant pi for the
iterate count, (ii) budgeted rotation-synthesis error per loader call, and (iii) counted no magic-state factories.

Per target (a, gate counts as qae_real.py: 540 ANDs, 381 rotations, 49 logical qubits per A):
  iterates M = C / (delta sqrt a), C = 6.96 (measured, median over 20 cells; qae_constant.txt; range 6.0-23.1), delta = 1%;
  synthesis budget over the deepest circuit: eps = delta a / (2 x rotations x (2 M + 1)) (M bounds the deepest depth);
  T per iterate = 2 (4 ANDs + t_rot(eps) rotations) + 8 qubits, t_rot = 1.15 log2(1/eps) + 9.2 (Bocharov et al. 2015).
Machine: physical error 1e-3, code cycle 1 us; failure budget 1% split equally between T states and data qubits.
Factories: Litinski (2019, Quantum 3, 205), Table 1, p_phys = 1e-3: (15-to-1)_{13,5,5} x (15-to-1)_{29,11,13}, p_out 3.3e-14,
  39,100 physical qubits, 97.5 code cycles per T state (one factory ~ 1.03e4 T/s); if T_total x p_out exceeds half the
  budget, (15-to-1)_{17,7,7} x (15-to-1)_{41,17,17} (4.5e-20, 73,400 qubits, 128 cycles).  Factories = ceil(rate / per-factory rate).
Data: 2 x logical patches for routing, 2 d^2 physical qubits each, d the smallest odd distance with
  0.1 (p / 1e-2)^((d + 1) / 2) x patches x cycles <= 0.5% (Fowler et al. 2012).
Not modelled: T-depth and reaction time (the rate is assumed sustainable by the circuit's parallel T layers), decoding.
Run: python3 ft_end_to_end.py > ft_end_to_end.txt
"""
import math
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, losses, PRINCIPAL
C, DELTA, P, CYC = 6.96, 0.01, 1e-3, 1e-6
ANDS, ROTS, NL = 3 * (128 + 2 * 20 + 2) + 2 * 8 + 8 + 6, 3 * 127, 49
FACT = [(3.3e-14, 39100, 97.5, "(15-to-1)13,5,5 x (15-to-1)29,11,13"), (4.5e-20, 73400, 128, "(15-to-1)17,7,7 x (15-to-1)41,17,17")]
sc = SCENARIOS["adb-base"]; term = term_distribution(annual_state_distribution(sc)); est = targets_from_distribution(term, sc)
L1, L2 = losses(sc); L = L1 + L2; Lm = L.max()
amps = [("E[L]", est[0] / Lm), ("P(both pay)", est[1]), ("P(L > USD 80m)", est[2]),
        ("E[(L - 80m)+]", float((term * (L > PRINCIPAL) * (L - PRINCIPAL)).sum()) / (Lm - PRINCIPAL)), ("P(both exhausted)", est[4])]
def target(a):
    M = C / (DELTA * math.sqrt(a)); eps_old = DELTA * a / (2 * ROTS); eps = eps_old / (2 * M + 1)
    tr = 1.15 * math.log2(1 / eps) + 9.2; tr_old = 1.15 * math.log2(1 / eps_old) + 9.2
    Ti = 2 * (4 * ANDS + tr * ROTS) + 8 * NL; Ti_old = 2 * (4 * ANDS + tr_old * ROTS) + 8 * NL
    return M, Ti, Ti_old
def machine(Ttot, rate):
    f = next(x for x in FACT if Ttot * x[0] <= 0.005); per = 1 / (f[2] * CYC); nf = math.ceil(rate / per)
    secs = Ttot / rate; cycles = secs / CYC; patches = 2 * NL
    d = next(d for d in range(3, 201, 2) if 0.1 * (P / 1e-2) ** ((d + 1) / 2) * patches * cycles <= 0.005)
    data = patches * 2 * d * d; return secs, d, data, nf, nf * f[1], f[3]
def fmt(s):
    for u, k in (("d", 86400), ("h", 3600), ("min", 60), ("s", 1)):
        if s >= k: return f"{s / k:.3g} {u}"
    return f"{s * 1e3:.3g} ms"
print(f"ADB bond, base scenario, plain QAE to {DELTA:.0%}; C = {C}; physical error {P:g}; code cycle 1 us\n")
print(f"{'target':20s} {'a':>9s} {'iterates':>9s} {'T/iterate':>10s} {'(per-call budget)':>17s} {'T total':>9s}")
tot = 0.0; rows = []
for nm, a in amps:
    M, Ti, To = target(a); tot += M * Ti; rows.append((nm, a, M * Ti))
    print(f"{nm:20s} {a:9.3g} {M:9.3g} {Ti:10.3g} {To:17.3g} {M * Ti:9.3g}")
print(f"{'all five':20s} {'':9s} {'':9s} {'':10s} {'':17s} {tot:9.3g}\n")
print(f"{'case':20s} {'T/s':>6s} | {'wall-clock':>10s} {'d':>3s} {'data qubits':>11s} {'factories':>9s} {'factory qubits':>14s} {'physical total':>14s} | factory")
for nm, Tt in (("all five targets", tot), ("P(both exhausted)", rows[-1][2])):
    for rate in (1e5, 1e6, 1e8):
        secs, d, data, nf, fq, fn = machine(Tt, rate)
        print(f"{nm:20s} {rate:6.0e} | {fmt(secs):>10s} {d:3d} {data:11.3g} {nf:9d} {fq:14.3g} {data + fq:14.3g} | {fn}")

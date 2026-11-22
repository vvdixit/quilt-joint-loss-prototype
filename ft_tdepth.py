"""
T-depth limit on the bond's fault-tolerant run time (Annex A18): ft_end_to_end.py divides T counts by a logical T rate, which a
single 49-qubit instance cannot sustain if its T gates are sequential.  Here: T-depth per Grover iterate, and the wall-clock
when every T layer costs a fixed time.

T-depth per application of A (plain QAE, the circuit of qae_real.py / ft_end_to_end.py):
  loader: each annual register is a binary tree of uniformly controlled rotations on 7 qubits, 127 rotations, all on
          successive targets and sequential (the three years in parallel): 127 x t_rot T layers, t_rot = 1.15 log2(1/eps) + 9.2
          with eps budgeted over the deepest circuit (as ft_end_to_end.py);
  oracle: Toffoli depth of the gate-level payout oracle (gate_oracle.build, compute + uncompute; CX and X free), one T layer
          per Toffoli layer (AND with measurement-based uncomputation, an optimistic count);
  iterate = A + A^dagger + reflection about |0..0> (multi-controlled Z on 49 qubits, ceil(log2 49) Toffoli layers).
Single instance: sequential T layers = iterates x T-depth per iterate.  Time per T layer: 1 us (reaction-limited, optimistic)
10 us (typical reaction time) or d us (a T by lattice surgery takes about d code cycles; d = 27 from ft_end_to_end.py at 1e6 T/s).
Iterates at the MLAE constant (10.06), since the parallel-copy model uses MLAE's schedule: >= 64 shots per depth on a doubling
schedule, deepest circuit k_max ~ iterates / 128 Grover steps, so about 128 copies bring the time down to the deepest circuit;
each copy needs its own data qubits, while the factories serve the total T rate.  Layer times 1, 10 and 27 us.
Run: python3 ft_tdepth.py > ft_tdepth.txt
"""
import math
from gate_oracle import build
C_, DELTA, ROTS = 10.06, 0.01, 3 * 127                      # MLAE constant: the schedule below is MLAE's
def toffoli_depth(gates, n):
    lev = [0] * n
    for g in gates:
        qs = g[1:]; d = max(lev[q] for q in qs) + (1 if g[0] == "ccx" else 0)
        for q in qs: lev[q] = d
    return max(lev)
D_or = max(toffoli_depth(*(lambda c: (c.gates, c.n))(build(t)[0])) for t in ("joint_attach", "both_exhausted", "loss_exceeds"))
ITERS = {k: v * 10.06 / 6.96 for k, v in {"E[L]": 2.78e3, "P(both pay)": 3.31e3, "P(L > USD 80m)": 6.34e3, "E[(L - 80m)+]": 1.17e4, "P(both exhausted)": 1.24e5}.items()}   # ft_end_to_end.txt at C = 6.96, rescaled to MLAE
A_ = {"E[L]": 0.0629, "P(both pay)": 0.0441, "P(L > USD 80m)": 0.012, "E[(L - 80m)+]": 0.00353, "P(both exhausted)": 3.16e-5}
T_TOTAL = 7.83e9 * 10.06 / 6.96                                                         # all five targets, ft_end_to_end.txt rescaled to MLAE
print(f"oracle Toffoli depth (largest of the three gate-level oracles, compute + copy + uncompute): {D_or}\n")
print(f"{'target':20s} {'iterates':>9s} {'t_rot':>6s} {'T-depth/iter':>12s} {'T layers':>10s} | {'1 instance, 1 / 10 / 27 us':>32s} | {'deepest circuit, 1 / 10 / 27 us':>32s}")
tot_layers = 0.0; deep = 0.0
for nm, M in ITERS.items():
    eps = DELTA * A_[nm] / (2 * ROTS * (2 * M + 1)); tr = 1.15 * math.log2(1 / eps) + 9.2
    dA = 127 * tr + D_or; dit = 2 * dA + math.ceil(math.log2(49)); L = M * dit; tot_layers += L
    kmax = M / 128; dd = kmax * dit; deep = max(deep, dd)
    f = lambda s: f"{s / 3600:.2g} h" if s >= 3600 else (f"{s / 60:.2g} min" if s >= 60 else f"{s:.2g} s")
    print(f"{nm:20s} {M:9.3g} {tr:6.1f} {dit:12.4g} {L:10.3g} | {f(L * 1e-6):>9s} / {f(L * 1e-5):>9s} / {f(L * 27e-6):>9s} | {f(dd * 1e-6):>9s} / {f(dd * 1e-5):>9s} / {f(dd * 27e-6):>9s}")
f = lambda s: f"{s / 3600:.3g} h" if s >= 3600 else (f"{s / 60:.3g} min" if s >= 60 else f"{s:.3g} s")
print(f"\nall five, one instance (MLAE, C = 10.06; T total {T_TOTAL:.3g}, 45% above the IQAE-constant count of ft_end_to_end.txt):")
for us in (1, 10, 27):
    print(f"  {us:2d} us per T layer: {f(tot_layers * us * 1e-6):>9s}; sustained T rate {T_TOTAL / (tot_layers * us * 1e-6):.2g} T/s")
print(f"about 128 parallel copies (one per group of >= 64 shots) bring the time to the deepest circuit: " + ", ".join(f"{f(deep * us * 1e-6)} at {us} us" for us in (1, 10, 27)))
print("qubits with copies: factories serve the total T rate and do not multiply; only data qubits do: at 1e8 T/s, 128 x 1.04e5 = 1.3e7 data")
print("qubits beside 3.8e8 in factories (ft_end_to_end.txt), about +3%; at 1e5-1e6 T/s one instance (or a few copies) already sustains the rate")

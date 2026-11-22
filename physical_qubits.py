"""Rough surface-code physical-qubit estimate for the plain-QAE circuits of qae_real.txt.

Rule of thumb (Fowler et al. 2012, Phys. Rev. A 86, 032324): logical error per qubit per code cycle
p_L(d) = 0.1 (p / p_th)^((d+1)/2), p_th = 1e-2; 2 d^2 physical qubits per logical qubit; one T gate
per d code cycles (serial); total failure budget 1%. A factor 2 is added for routing space.
Magic-state factories are NOT included. This is an order-of-magnitude estimate only.
"""
import math

P, PTH, BUDGET, ROUTING = 1e-3, 1e-2, 1e-2, 2.0
# (name, logical qubits, T per iterate, iterates) for the most expensive target of each pool (qae_real.txt)
CASES = [
    ("ADB bond, P(both pay)",          49, 2.99e4, 1.50e3),
    ("ADB bond, P(both exhausted)",    49, 3.90e4, 5.59e4),
    ("Central Asia, P(>=2 exhausted)", 373, 1.33e5, 1.91e4),
    ("India 36, P(>=10 exhausted)",    331, 1.65e5, 2.44e4),
]
print(f"physical error {P:g}, threshold {PTH:g}, failure budget {BUDGET:g}, routing x{ROUTING:g}, no T factories")
print(f"{'case':34s} {'logical':>7s} {'T total':>9s} {'d':>3s} {'physical':>10s}")
for name, nl, t_it, its in CASES:
    t_total = t_it * its
    for d in range(3, 101, 2):
        cycles = t_total * d
        if nl * cycles * 0.1 * (P / PTH) ** ((d + 1) / 2) < BUDGET:
            break
    print(f"{name:34s} {nl:7d} {t_total:9.2e} {d:3d} {ROUTING * nl * 2 * d * d:10.2e}")

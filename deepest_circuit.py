"""
Deepest single circuit under the estimator we actually use (maximum likelihood, >= 64 shots per depth on the doubling schedule
k = 0, 1, 2, 4, ..., 2^m), replacing Table 5's single-depth values (which assumed one circuit at the ideal constant pi).
Total Grover iterates M = C / (delta sqrt a) with the measured MLAE constant C = 10.06 (qae_constant.txt); the schedule puts
~4 x 64 x 2^m iterates in all, so the deepest depth is k_max = largest power of two <= M / 128.  The deepest circuit is A
followed by k_max Grover iterates: two-qubit gates ~ (k_max + 1/2) x iterate CX (all-to-all, qiskit_circuit.txt), T gates ~
(k_max + 1/2) x T per iterate (qae_real.txt).  Compared with AWS's planned early error-corrected machine (about 10^6 operations).
Run: python3 deepest_circuit.py > deepest_circuit.txt
"""
import math
C = 10.06
CASES = [("joint attachment (both pay)", 0.04414, 1656, 2.99e4), ("pool loss > USD 80m", 0.01205, 1725, 3.15e4), ("joint exhaustion", 3.163e-5, 1508, 3.90e4)]
print(f"MLAE, >= 64 shots per depth, C = {C}; deepest circuit = A + k_max iterates\n")
print(f"{'target':28s} {'delta':>5s} {'iterates M':>10s} {'k_max':>6s} | {'2q gates (all-to-all)':>21s} {'T gates':>9s} | vs 1e6 operations")
for nm, a, cx, T in CASES:
    for d in (0.10, 0.01):
        M = C / (d * math.sqrt(a)); k = 2 ** max(0, int(math.floor(math.log2(max(M / 128, 1)))))
        cxd = (k + 0.5) * cx; Td = (k + 0.5) * T
        print(f"{nm:28s} {d:5.0%} {M:10.3g} {k:6d} | {cxd:21.2g} {Td:9.2g} | {'fits' if Td + cxd < 1e6 else 'exceeds'}")

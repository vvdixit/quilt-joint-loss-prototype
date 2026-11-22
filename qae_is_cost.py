"""
Construction estimate (not built) of the extra gate cost of importance-sampled QAE on the ADB bond, per Grover iterate.

The loader prepares the three annual registers from q instead of p (same rotation-tree cost).  The payoff rotation must
make P(good | path) = f w / W with w = prod_y p(s_y)/q(s_y):
  1. per year, a table lookup (QROM, unary iteration; Babbush et al. 2018) of log(p/q) for the 100 annual states into a
     b-bit register: about L - 1 = 99 Toffoli, uncomputed by measurement at no Toffoli cost (Berry et al. 2019);
  2. two b-bit additions of the yearly logs (Cuccaro, 2b Toffoli each), plus for the two expectation targets a lookup of
     log f from the loss register (65 levels) and one more addition;
  3. the angle theta = arcsin(sqrt(exp(x) / W)) by piecewise cubic evaluation (Haener, Roetteler & Svore 2018):
     about 3 multiplications of b bits (b^2 Toffoli each) and a 16-piece selection (16 b Toffoli);
  4. b controlled Ry rotations on the objective qubit (2b arbitrary rotations).
Compute and uncompute (x 2) in A and in A^dagger (x 2).  b = 20 bits.  Toffoli = 4 T; rotation = 1.15 log2(1/eps) + 9.2 T, eps = 1e-10.
Run: python3 qae_is_cost.py > qae_is_cost.txt
"""
import math
b, T_ROT = 20, 1.15 * math.log2(1e10) + 9.2
for label, expect in (("probability targets", False), ("expectation targets", True)):
    tof = 3 * 99 + 2 * 2 * b + (65 + 2 * b if expect else 0) + 3 * b * b + 16 * b
    rot = 2 * b
    it_tof = 2 * 2 * tof; it_rot = 2 * rot                     # A and A^dagger, compute + uncompute (rotations once each way)
    T = 4 * it_tof + T_ROT * it_rot
    qubits = 3 * b + b + 3 * b + b + (b if expect else 0)     # yearly logs, sum, function workspace, angle, log f
    print(f"{label:21s}: extra per Grover iterate {it_tof:6d} Toffoli + {it_rot} rotations = {T:8.0f} T; about {qubits} extra logical qubits")
print("Reference: the bond's plain iterate costs 2.9-3.9e4 T and 49 logical qubits (qae_real.txt).")

# Noise: two-qubit gates of the weight alone (Toffoli = 6 CX), and the fraction of signal surviving a global depolarising
# model, fidelity ~ (1 - p2)^CX, for one application of A (k = 0) and for one Grover step (k = 1, three A-applications).
tof_A = 3 * 99 + 2 * 2 * b + 3 * b * b + 16 * b          # compute part of the weight in one A (probability targets)
cx_A = 2 * 6 * tof_A                                     # compute + uncompute
print(f"\nweight alone, one application of A: about {cx_A} two-qubit gates (Toffoli = 6 CX)")
for p2 in (1e-3, 1e-4, 1e-5):
    print(f"  two-qubit error {p2:.0e}: surviving signal ~ {(1 - p2) ** cx_A:.2g} at k = 0, {(1 - p2) ** (3 * cx_A):.2g} at k = 1")

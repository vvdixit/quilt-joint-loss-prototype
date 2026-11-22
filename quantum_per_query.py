"""
Accuracy per query: quantum amplitude estimation (QAE) against the brief's four samplers, all five ADB targets, base scenario.

Circuit (8 qubits, exact for each target): a 7-qubit loader prepares the exact three-year joint state of the bond
(5 x 5 earthquake steps x 2 x 2 rain triggers = 100 states, computed classically by adb_model.term_distribution), and a
uniformly controlled Ry on qubit 7 writes the target's payoff f(s) in [0, 1] (indicator for the three probabilities,
L / L_max and (L - 80m)+ / (L_max - 80m) for the two expectations).  P(qubit 7 = 1) = a = sum_s p(s) f(s).
Grover iterate Q = A S_0 A^dagger S_chi.  Checked on the statevector: P(good | Q^k A) = sin^2((2k + 1) theta), k = 0..3.

Note: the loader uses the exact three-year distribution, so this tests the ESTIMATION step (accuracy per oracle query),
not the model; the full-resolution 52-qubit circuit (qiskit_circuit.py) builds the three-year state from annual
registers and has the same amplitude, so its ideal accuracy per query is the same.

Ideal estimation: maximum-likelihood amplitude estimation (Suzuki et al. 2020), schedule fixed by the budget alone:
k in {0, 1, 2, 4, ..., 2^m}, m the largest with at least 64 shots per k (one rule for all targets; with 16 shots the
likelihood sometimes locks onto a wrong peak and the error stops falling); shots = floor(budget / sum(2k + 1)); a query is one
oracle call (2k + 1 per shot).  200 repeats.  Samplers: brief_samplers.txt (4,096 / 16,384 / 65,536 paths, 100 repeats).
Noise: Aer density matrix, depolarising 2q error p2 on cx, p2/10 on 1q gates, readout error on qubit 7; plain MLAE and a
noise-aware likelihood p_k = d_k sin^2((2k+1) theta) + (1 - d_k)/2, d_k = exp(-lam * cx_k), readout known.
Run: python3 quantum_per_query.py > quantum_per_query.txt
"""
import math, sys, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation, UCRYGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, losses, PRINCIPAL, TARGET_NAMES

BASIS = ["cx", "rz", "sx", "x"]
sc = SCENARIOS["adb-base"]
term = term_distribution(annual_state_distribution(sc)); exact = targets_from_distribution(term, sc)
L1, L2 = losses(sc); L = L1 + L2; Lmax = L.max()
p = np.zeros(128); f = {}
idx = lambda a, b, r1, r2: a + 5 * b + 25 * r1 + 50 * r2
F = {n: np.zeros(128) for n in range(5)}
for (a, b, r1, r2), pr in np.ndenumerate(term):
    s = idx(a, b, r1, r2); p[s] = pr; l1, l2, l = L1[a, b, r1, r2], L2[a, b, r1, r2], L[a, b, r1, r2]
    F[0][s] = l / Lmax; F[1][s] = float(l1 > 0 and l2 > 0); F[2][s] = float(l > PRINCIPAL)
    F[3][s] = max(l - PRINCIPAL, 0) / (Lmax - PRINCIPAL); F[4][s] = float(l1 == PRINCIPAL and l2 == PRINCIPAL)
scale = [Lmax, 1, 1, Lmax - PRINCIPAL, 1]
amp = [float(p @ F[n]) for n in range(5)]
for n in range(5): assert abs(amp[n] * scale[n] / exact[n] - 1) < 1e-12

def circuits(n):
    A = QuantumCircuit(8); A.append(StatePreparation(np.sqrt(p)), range(7))
    A.append(UCRYGate(list(2 * np.arcsin(np.sqrt(F[n])))), [7] + list(range(7)))
    S0 = QuantumCircuit(8); S0.x(range(8)); S0.h(7); S0.mcx(list(range(7)), 7); S0.h(7); S0.x(range(8))
    Q = QuantumCircuit(8); Q.z(7); Q.compose(A.inverse(), inplace=True); Q.compose(S0, inplace=True); Q.compose(A, inplace=True)
    At = transpile(A, basis_gates=BASIS, optimization_level=3); Qt = transpile(Q, basis_gates=BASIS, optimization_level=3)
    return At, Qt

def power(At, Qt, k):
    c = At.copy()
    for _ in range(k): c.compose(Qt, inplace=True)
    return c

def good(c, sim=None, noise=None):
    if sim is None: return float(Statevector(c).probabilities([7])[1])
    d = c.copy(); d.save_probabilities([7]); return float(sim.run(d, noise_model=noise).result().data(0)["probabilities"][1])

GRID = np.linspace(1e-6, math.pi / 2 - 1e-6, 400001)
def mlae(hits, shots, ks, grid=GRID):
    ll = np.zeros_like(grid)
    for h, k in zip(hits, ks):
        q = np.clip(np.sin((2 * k + 1) * grid) ** 2, 1e-300, 1 - 1e-16); ll += h * np.log(q) + (shots - h) * np.log1p(-q)
    i = int(np.argmax(ll)); lo, hi = grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)]
    if grid is GRID: return mlae(hits, shots, ks, np.linspace(lo, hi, 2001))
    return math.sin(grid[i]) ** 2

def mlae_noise(hits, shots, ks, cxs, read):
    th = np.linspace(1e-6, math.pi / 2 - 1e-6, 40001)[:, None]; lam = np.linspace(0, 0.004, 81)[None, :]; ll = 0.0
    for h, k, c in zip(hits, ks, cxs):
        d = np.exp(-lam * c); q = d * np.sin((2 * k + 1) * th) ** 2 + (1 - d) / 2; q = q * (1 - read) + (1 - q) * read
        q = np.clip(q, 1e-300, 1 - 1e-16); ll = ll + h * np.log(q) + (shots - h) * np.log1p(-q)
    i, j = np.unravel_index(np.argmax(ll), ll.shape); return math.sin(th[i, 0]) ** 2

def schedule(budget, min_shots=64):
    best = None
    for m in range(0, 14):
        ks = [0] + [2 ** j for j in range(m + 1)]; tot = sum(2 * k + 1 for k in ks)
        if budget // tot >= min_shots: best = (ks, budget // tot)
    return best

samplers = {}
for line in open("brief_samplers.txt"):
    if line.startswith("Budget N="): N = int(line.split("=")[1].split()[0].replace(",", ""))
    for nm in ("monte_carlo", "sobol", "stratified", "importance"):
        if line.startswith(nm): samplers[(N, nm)] = [float(x.rstrip("%")) for x in line.split()[1:]]

rng = np.random.default_rng(2026); R = 200
print("exact: " + ", ".join(f"{t} {v:.6g}" for t, v in zip(TARGET_NAMES, exact)))
print(f"amplitudes a: " + ", ".join(f"{a:.4e}" for a in amp))
built = {}
print("\n=== Circuits (8 qubits, transpiled to cx/rz/sx/x, all-to-all) and statevector check ===")
for n in range(5):
    At, Qt = circuits(n); built[n] = (At, Qt); th = math.asin(math.sqrt(amp[n]))
    err = max(abs(good(power(At, Qt, k)) - math.sin((2 * k + 1) * th) ** 2) for k in range(4))
    print(f"  {TARGET_NAMES[n]:20s} loader+payoff A: {At.count_ops().get('cx', 0):4d} cx | Grover iterate Q: {Qt.count_ops().get('cx', 0):4d} cx, depth {Qt.depth():5d} | max |P(good) - sin^2| k=0..3: {err:.1e}", flush=True)

print("\n=== Noise-free accuracy per query: relative RMSE (lower is better), 200 repeats ===")
print(f"{'target':20s} {'budget':>7s} {'QAE queries':>11s} {'k max':>6s} {'QAE':>7s} {'plain MC':>9s} {'best of brief four':>20s} {'ratio':>6s}")
ideal = {}
for n in range(5):
    th = math.asin(math.sqrt(amp[n]))
    for B in (4096, 16384, 65536):
        ks, shots = schedule(B); q = shots * sum(2 * k + 1 for k in ks)
        P = [math.sin((2 * k + 1) * th) ** 2 for k in ks]
        est = np.array([mlae([rng.binomial(shots, x) for x in P], shots, ks) for _ in range(R)])
        e = 100 * math.sqrt(np.mean((est / amp[n] - 1) ** 2)); ideal[(n, B)] = e
        row = {nm: samplers[(B, nm)][n] for nm in ("monte_carlo", "sobol", "stratified", "importance")}
        bn = min(("sobol", "stratified", "importance", "monte_carlo"), key=lambda z: row[z])
        print(f"{TARGET_NAMES[n]:20s} {B:7d} {q:11d} {ks[-1]:6d} {e:6.1f}% {row['monte_carlo']:8.1f}% {row[bn]:12.1f}% {bn:>7s} {row[bn] / e:6.2f}", flush=True)

print("\n=== Noisy runs (Aer density matrix), 16,384-query budget, 100 repeats ===")
sim = AerSimulator(method="density_matrix")
for p2, read in ((1e-3, 5e-3), (1e-4, 1e-3)):
    nm = NoiseModel(); nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"]); nm.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x"])
    for n in range(5):
        At, Qt = built[n]; th = math.asin(math.sqrt(amp[n]))
        for label, kcap in (("shallow, k <= 2", 2), ("shallow, k <= 4", 4)):
            if kcap is None: ks, shots = schedule(16384)
            else:
                ks = [k for k in (0, 1, 2, 4) if k <= kcap]; shots = 16384 // sum(2 * k + 1 for k in ks)
            t = time.time(); P = []
            for k in ks:
                g = good(power(At, Qt, k), sim, nm); P.append(g * (1 - read) + (1 - g) * read)
            cxs = [At.count_ops().get("cx", 0) + k * Qt.count_ops().get("cx", 0) for k in ks]
            hits = [[rng.binomial(shots, x) for x in P] for _ in range(100)]
            e1 = np.array([mlae(h, shots, ks) for h in hits]); e2 = np.array([mlae_noise(h, shots, ks, cxs, read) for h in hits])
            r1 = 100 * math.sqrt(np.mean((e1 / amp[n] - 1) ** 2)); r2 = 100 * math.sqrt(np.mean((e2 / amp[n] - 1) ** 2))
            print(f"  2q {p2:.0e} readout {read:.0e} | {TARGET_NAMES[n]:20s} | {label:16s} k max {ks[-1]:4d}: plain MLAE {r1:7.1f}% | noise-aware {r2:6.1f}% (bias {100 * (e2.mean() / amp[n] - 1):+.1f}%) | ideal {ideal[(n, 16384)]:.1f}% | {time.time() - t:.0f} s", flush=True)

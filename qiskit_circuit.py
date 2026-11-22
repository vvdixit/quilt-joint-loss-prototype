"""
Qiskit circuits for the ADB two-country bond (proposal Sections 3.2, 3.3, 4.1).   Qiskit 2.6, Aer 0.18.

Part 1  Full-resolution circuit.  Loader: StatePreparation of the annual joint state on 8 qubits (fields a, b: 3 bits
        each, r1, r2), three copies.  Oracle: the X / CX / CCX circuit of gate_oracle.py, as a phase oracle on an
        objective qubit held in |->.  Grover iterate Q = A S_0 A^dagger S_chi, with S_0 a Toffoli ladder on the
        oracle's clean ancillas.  Transpiled to {cx, rz, sx, x} for all-to-all connectivity and for a heavy-hex
        lattice (distance 7, 115 qubits): qubits, two-qubit gates, depth.  The loader is checked on the statevector;
        the oracle was checked on all 10^6 paths in gate_oracle.py (a 52-qubit statevector is out of reach).
Part 2  Coarse joint-attachment circuit, small enough to simulate with noise.  One 'attached' bit per country and
        year (attached = any earthquake step or rain trigger that year): 6 data qubits, two flag qubits (f_c = OR over
        the years), phase flip by CZ(f_1, f_2).  This encoding is exact for the joint-attachment target.  Circuits
        Q^k A for k = 0..3 are transpiled for both layouts and simulated with Aer's density-matrix method under
        depolarising gate noise and readout error; amplitude is estimated by maximum-likelihood amplitude estimation
        (Suzuki et al. 2020) from sampled shots, with and without a noise-aware likelihood, and compared with Monte Carlo at the same number of oracle queries.
Run: python3 qiskit_circuit.py > qiskit_circuit.txt   (about 20 minutes; 'part2' as an argument runs Part 2 only)
"""
import math, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution
from gate_oracle import build, mcx, Circuit

BASIS = ["cx", "rz", "sx", "x"]

def counts(qc):
    ops = qc.count_ops(); used = {q for inst in qc.data for q in inst.qubits}
    return dict(qubits=len(used), cx=ops.get("cx", 0), depth=qc.depth(), depth2=qc.depth(lambda i: i.operation.num_qubits == 2))

def to_qiskit(gates, n):
    qc = QuantumCircuit(n)
    for g in gates: getattr(qc, g[0])(*g[1:])
    return qc

def compact(qc):
    """drop idle qubits (a transpiled circuit carries the whole device)."""
    used = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits}); pos = {u: k for k, u in enumerate(used)}
    out = QuantumCircuit(len(used), qc.num_clbits)
    for inst in qc.data:
        out.append(inst.operation, [pos[qc.find_bit(q).index] for q in inst.qubits], [qc.find_bit(c).index for c in inst.clbits])
    return out

# ------------------------------------------------------------------------------------------------ Part 1
def full_resolution(sc):
    ann = annual_state_distribution(sc); amp = np.zeros(256)
    for a in range(5):
        for b in range(5):
            for r1 in range(2):
                for r2 in range(2): amp[a + 8 * b + 64 * r1 + 128 * r2] = math.sqrt(ann[a, b, r1, r2])
    load = QuantumCircuit(8); load.append(StatePreparation(amp), range(8))
    p = Statevector(load).probabilities(); print(f"loader: max |p - p_annual| on the 8-qubit statevector = {np.abs(p - amp ** 2).max():.1e}")
    heavy = CouplingMap.from_heavy_hex(7)
    print(f"\n{'block':42s} | {'all-to-all: qubits':>18s} {'cx':>7s} {'depth':>7s} {'2q depth':>8s} | {'heavy-hex: qubits':>17s} {'cx':>7s} {'depth':>7s} {'2q depth':>8s}")
    def row(name, qc, level=2):
        a = counts(transpile(qc, basis_gates=BASIS, optimization_level=level, seed_transpiler=1))
        h = counts(transpile(qc, basis_gates=BASIS, coupling_map=heavy, optimization_level=level, seed_transpiler=1))
        print(f"{name:42s} | {a['qubits']:18d} {a['cx']:7d} {a['depth']:7d} {a['depth2']:8d} | {h['qubits']:17d} {h['cx']:7d} {h['depth']:7d} {h['depth2']:8d}", flush=True)
        return a, h
    row("loader, one annual register (8 qubits)", load, 3)
    for target in ("joint_attach", "loss_exceeds", "both_exhausted"):
        C, yr, obj = build(target); n = C.n
        data = [q for y in yr for q in y["a"] + y["b"] + [y["r1"], y["r2"]]]; clean = [q for q in range(n) if q not in data and q != obj]
        orc = to_qiskit(C.gates, n); row(f"oracle, {target}", orc)
        A = QuantumCircuit(n)
        for t in range(3): A.append(StatePreparation(amp), yr[t]["a"] + yr[t]["b"] + [yr[t]["r1"], yr[t]["r2"]])
        R = Circuit(); R.n = n                                                   # S_0: phase flip on |0..0> of the data
        for q in data: R.x(q)
        mcx(R, data, obj, clean)
        for q in data: R.x(q)
        Q = QuantumCircuit(n); Q.compose(orc, inplace=True); Q.compose(A.inverse(), inplace=True)
        Q.compose(to_qiskit(R.gates, n), inplace=True); Q.compose(A, inplace=True)
        a, h = row(f"Grover iterate, {target}", Q)
        k = {"joint_attach": 20, "loss_exceeds": 39, "both_exhausted": 914}[target]
        print(f"    deepest circuit for +-10% (k = {k}): about {k * a['cx']:.1e} cx all-to-all, {k * h['cx']:.1e} cx heavy-hex")

# ------------------------------------------------------------------------------------------------ Part 2
def coarse_circuits(sc):
    ann = annual_state_distribution(sc); p4 = np.zeros(4)                         # index = att1 + 2 att2
    for a in range(5):
        for b in range(5):
            for r1 in range(2):
                for r2 in range(2): p4[int(a > 0 or r1) + 2 * int(b > 0 or r2)] += ann[a, b, r1, r2]
    d1, d2, f1, f2 = [0, 2, 4], [1, 3, 5], 6, 7
    A = QuantumCircuit(8)
    for t in range(3): A.append(StatePreparation(np.sqrt(p4)), [d1[t], d2[t]])
    def flags(qc):
        for d, f in ((d1, f1), (d2, f2)):
            qc.x(d); qc.mcx(d, f); qc.x(f); qc.x(d)                               # f = OR(d)
    comp = QuantumCircuit(8); flags(comp)
    orc = QuantumCircuit(8); orc.compose(comp, inplace=True); orc.cz(f1, f2); orc.compose(comp.inverse(), inplace=True)
    S0 = QuantumCircuit(8); S0.x(range(6)); S0.h(5); S0.mcx(list(range(5)), 5); S0.h(5); S0.x(range(6))
    Q = QuantumCircuit(8); Q.compose(orc, inplace=True); Q.compose(A.inverse(), inplace=True); Q.compose(S0, inplace=True); Q.compose(A, inplace=True)
    circs = []
    for k in range(4):
        qc = QuantumCircuit(8, 2); qc.compose(A, inplace=True)
        for _ in range(k): qc.compose(Q, inplace=True)
        qc.compose(comp, inplace=True); qc.measure([f1, f2], [0, 1]); circs.append(qc)
    return circs, p4

def good_prob(qc, noise=None):
    sim = AerSimulator(method="density_matrix", noise_model=noise)
    c = qc.remove_final_measurements(inplace=False); meas = [qc.find_bit(inst.qubits[0]).index for inst in qc.data if inst.operation.name == "measure"]
    c.save_probabilities(meas); pr = sim.run(c).result().data(0)["probabilities"]
    if noise is not None and READ > 0:                                           # symmetric readout error on both flags
        M = np.array([[1 - READ, READ], [READ, 1 - READ]]); pr = np.kron(M, M) @ pr
    return float(pr[3])

def mlae(hits, shots, ks):
    th = np.linspace(1e-4, math.pi / 2 - 1e-4, 20001); ll = np.zeros_like(th)
    for h, k in zip(hits, ks):
        p = np.clip(np.sin((2 * k + 1) * th) ** 2, 1e-12, 1 - 1e-12); ll += h * np.log(p) + (shots - h) * np.log(1 - p)
    return math.sin(th[np.argmax(ll)]) ** 2

def mlae_noise(hits, shots, ks, cxs, read):
    """noise-aware likelihood (after Tanaka et al. 2021): depolarising decay exp(-lam * cx count) toward the mixed value 1/4
    of the two flag qubits, known symmetric readout error; theta and lam fitted jointly."""
    th = np.linspace(1e-4, math.pi / 2 - 1e-4, 4001)[:, None]; lam = np.linspace(0.0, 0.01, 101)[None, :]; ll = 0.0
    for h, k, c in zip(hits, ks, cxs):
        f = np.exp(-lam * c); p = f * np.sin((2 * k + 1) * th) ** 2 + (1 - f) * 0.25
        g = p * (1 - read) ** 2 + (1 - p) * read * (1 - read) * (2 / 3) + (1 - p) * read ** 2 * (1 / 3)   # approximate readout model
        g = np.clip(g, 1e-12, 1 - 1e-12); ll = ll + h * np.log(g) + (shots - h) * np.log(1 - g)
    i, j = np.unravel_index(np.argmax(ll), ll.shape); return math.sin(th[i, 0]) ** 2

if __name__ == "__main__":
    sc = SCENARIOS["adb-base"]; exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)[1]
    import sys
    if "part2" not in sys.argv:
        print("=== Part 1: full-resolution circuit, transpiled to {cx, rz, sx, x} ==="); t0 = time.time(); full_resolution(sc); print(f"({time.time() - t0:.0f} s)", flush=True)
    print("\n=== Part 2: coarse joint-attachment circuit (exact encoding of the target), k = 0..3 ===")
    circs, p4 = coarse_circuits(sc)
    a0 = Statevector(circs[0].remove_final_measurements(inplace=False)).probabilities([6, 7])[3]
    print(f"prepared amplitude a = {a0:.6e}; exact joint attachment = {exact:.6e}; rel. diff {abs(a0 / exact - 1):.1e}")
    theta = math.asin(math.sqrt(exact)); layouts = {"all-to-all": None, "heavy-hex": CouplingMap.from_heavy_hex(3)}
    rng = np.random.default_rng(7); ks = [0, 1, 2, 3]
    for lname, cm in layouts.items():
        tc = [compact(transpile(c, basis_gates=BASIS, coupling_map=cm, optimization_level=3, seed_transpiler=1)) for c in circs]
        print(f"\n{lname}: " + "; ".join(f"k={k}: {counts(c)['qubits']} qubits, {counts(c)['cx']} cx, 2q depth {counts(c)['depth2']}" for k, c in zip(ks, tc)))
        for label, p2, READ in (("no noise", 0.0, 0.0), ("2q error 1e-3, 1q 1e-4, readout 5e-3", 1e-3, 5e-3), ("2q error 3e-3, 1q 3e-4, readout 1e-2", 3e-3, 1e-2),
                                ("2q error 1e-2, 1q 1e-3, readout 2e-2", 1e-2, 2e-2)):
            nm = None
            if p2 > 0:
                nm = NoiseModel(); nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"]); nm.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x"])
            pk = [good_prob(c, nm) for c in tc]
            line = f"  {label:38s} P(good) k=0..3: " + " ".join(f"{p:.4f}" for p in pk) + "  (ideal " + " ".join(f"{math.sin((2 * k + 1) * theta) ** 2:.4f}" for k in ks) + ")"
            print(line)
            for shots in (250, 1000, 4000):
                est = np.array([mlae(rng.binomial(shots, pk), shots, ks) for _ in range(400)]); queries = shots * sum(2 * k + 1 for k in ks)
                rmse = math.sqrt(np.mean((est / exact - 1) ** 2)); bias = est.mean() / exact - 1; mc = math.sqrt((1 - exact) / (exact * queries))
                msg = f"      {shots:5d} shots per k ({queries:6d} queries): amplitude-estimation rel. RMSE {rmse:6.1%} (bias {bias:+6.1%}) | Monte Carlo at equal queries {mc:5.1%}"
                if p2 > 0:
                    cxs = [counts(c)["cx"] for c in tc]; e2 = np.array([mlae_noise(rng.binomial(shots, pk), shots, ks, cxs, READ) for _ in range(100)])
                    msg += f" | noise-aware fit: RMSE {math.sqrt(np.mean((e2 / exact - 1) ** 2)):6.1%} (bias {e2.mean() / exact - 1:+6.1%})"
                print(msg, flush=True)

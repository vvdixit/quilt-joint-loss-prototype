"""Initial Amazon Braket test of the Track B circuits, run locally (free, no AWS account).

The 8-qubit joint-attachment circuits of qiskit_circuit.py (Part 2; exact encoding of P(both countries pay), k = 0..3
Grover repetitions) are transpiled in Qiskit to {cx, rz, sx, x}, rebuilt gate by gate as Braket circuits, and run on
Braket's LocalSimulator with SAMPLED shots, the same submission path a hardware task uses (swap the device for an
AwsDevice ARN). Noise-free: state-vector simulator 'braket_sv'. Noisy: density-matrix simulator 'braket_dm' with
two-qubit depolarising 1e-3 on every CNOT, 1e-4 on single-qubit gates and 5e-3 bit-flip readout on the two flags.
Amplitude estimated by maximum likelihood (plain, and the noise-aware fit of qiskit_circuit.py).

Run: .venv/bin/python3 braket_local_test.py > braket_local_test.txt
"""
import math, time, numpy as np
from qiskit import transpile
from braket.circuits import Circuit, Noise
from braket.devices import LocalSimulator
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution
from qiskit_circuit import coarse_circuits, compact, counts, mlae, mlae_noise, BASIS

def to_braket(qc):
    c = Circuit()
    for inst in qc.data:
        name = inst.operation.name; q = [qc.find_bit(x).index for x in inst.qubits]
        if name == "cx": c.cnot(q[0], q[1])
        elif name == "rz": c.rz(q[0], float(inst.operation.params[0]))
        elif name == "sx": c.v(q[0])
        elif name == "x": c.x(q[0])
        elif name in ("measure", "barrier"): continue
        else: raise ValueError(name)
    for i in range(qc.num_qubits):                                   # keep idle qubits so indices stay 0..7
        if i not in c.qubits: c.i(i)
    return c

def hits_from(result, f1=6, f2=7):
    return sum(n for b, n in result.measurement_counts.items() if b[f1] == "1" and b[f2] == "1")

if __name__ == "__main__":
    sc = SCENARIOS["adb-base"]; exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)[1]
    circs, _ = coarse_circuits(sc); ks = [0, 1, 2, 3]; theta = math.asin(math.sqrt(exact))
    tc = [compact(transpile(c, basis_gates=BASIS, optimization_level=3, seed_transpiler=1)) for c in circs]
    bc = [to_braket(c) for c in tc]; cxs = [counts(c)["cx"] for c in tc]
    print(f"exact joint attachment a = {exact:.6e}")
    print("Braket circuits: " + "; ".join(f"k={k}: {c.qubit_count} qubits, {cx} CNOT, depth {c.depth}" for k, c, cx in zip(ks, bc, cxs)))
    sv = LocalSimulator("braket_sv"); dm = LocalSimulator("braket_dm")
    # check: exact probabilities from Braket match the ideal sin^2((2k+1) theta)
    pr = []
    for c in bc:
        cc = c.copy(); cc.probability(target=[6, 7]); pr.append(float(sv.run(cc, shots=0).result().values[0][3]))
    print("Braket exact P(both flags) k=0..3: " + " ".join(f"{p:.6f}" for p in pr) + " | ideal " + " ".join(f"{math.sin((2*k+1)*theta)**2:.6f}" for k in ks))
    noisy = []
    for c in bc:
        n = c.copy(); n.apply_gate_noise(Noise.TwoQubitDepolarizing(1e-3), target_gates=[__import__("braket.circuits", fromlist=["Gate"]).Gate.CNot])
        G = __import__("braket.circuits", fromlist=["Gate"]).Gate
        n.apply_gate_noise(Noise.Depolarizing(1e-4), target_gates=[G.V, G.X, G.Rz]); n.apply_readout_noise(Noise.BitFlip(5e-3), target_qubits=[6, 7]); noisy.append(n)
    for label, dev, cl in (("noise-free, braket_sv", sv, bc), ("2q error 1e-3, 1q 1e-4, readout 5e-3, braket_dm", dm, noisy)):
        for shots in (250, 1000):
            reps = 20; est, est2 = [], []; t0 = time.time()
            for r in range(reps):
                hits = [hits_from(dev.run(c, shots=shots).result()) for c in cl]
                est.append(mlae(hits, shots, ks))
                if "dm" in label: est2.append(mlae_noise(hits, shots, ks, cxs, 5e-3))
            est = np.array(est); q = shots * sum(2 * k + 1 for k in ks); mc = math.sqrt((1 - exact) / (exact * q))
            msg = (f"{label:48s} {shots:5d} shots per k ({q:6d} queries), {reps} runs: MLAE rel. RMSE {math.sqrt(np.mean((est/exact-1)**2)):6.1%}"
                   f" (bias {est.mean()/exact-1:+6.1%})")
            if est2: e2 = np.array(est2); msg += f" | noise-aware RMSE {math.sqrt(np.mean((e2/exact-1)**2)):6.1%} (bias {e2.mean()/exact-1:+6.1%})"
            print(msg + f" | Monte Carlo {mc:5.1%} | {time.time()-t0:.1f} s", flush=True)
    print("Hardware: replace LocalSimulator with braket.aws.AwsDevice('<device ARN>'); the circuits run unchanged after the device's own compiler.")

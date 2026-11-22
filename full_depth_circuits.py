"""
Full-depth circuit simulation: removes 'emulated beyond k = 3'.  Re-runs the three quantum accuracy-per-query studies with
every shot drawn from the CIRCUIT's own output probability at that depth, P(good | Q^k A |0>), computed by statevector
simulation for every depth k the estimator can ask for (up to the budget's limit), instead of from the law sin^2((2k+1) theta).

  plain   quantum_per_query25.py (MLAE, 25 cells + schedule sensitivity) and quantum_iqae25.py (IQAE): the exact 8-qubit
          circuits of quantum_per_query.py (7-qubit loader of the three-year state + payoff Ry), transpiled by Qiskit to
          cx/rz/sx/x; Q^k A is applied as the 256 x 256 unitary of the transpiled gates, k = 0..2,047.
  is      quantum_is25.py (importance-sampled loading, IQAE and MLAE): a 22-qubit circuit = three 7-qubit ANNUAL registers,
          each loaded from the brief's importance-sampling law q_lam (a real orthogonal state-preparation unitary with
          first column sqrt(q_lam)), and a payoff qubit rotated by Ry(2 asin sqrt(f w / W)) controlled on the whole path
          (w = product of p/q over the three years).  Statevector (4.2 million amplitudes) at every depth up to the
          budget's limit (k <= 127 at 16,384 queries, 511 at 65,536).  The path-controlled rotation is applied as an exact
          multiplexed operation, NOT decomposed into gates (its gate cost by the arithmetic route is in qae_is_cost.txt).
Same random seeds and call order as the original scripts, so any difference in the printed tables is due to the circuits.
Run: python3 full_depth_circuits.py plain-mlae > full_depth_plain_mlae.txt   (also plain-iqae, is)
"""
import math, sys, itertools, numpy as np, warnings
warnings.filterwarnings("ignore")
MODE = sys.argv[1]
DEV = {"max": 0.0, "kmax": 0, "cells": 0}

def plain_probs(sc, n, kmax=2047):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation, UCRYGate
    from qiskit.quantum_info import Statevector, Operator
    from adb_model import annual_state_distribution, term_distribution, losses, PRINCIPAL
    term = term_distribution(annual_state_distribution(sc)); L1, L2 = losses(sc); L = L1 + L2; Lm = L.max()
    f = [L / Lm, ((L1 > 0) & (L2 > 0)) * 1.0, (L > PRINCIPAL) * 1.0, np.maximum(L - PRINCIPAL, 0) / (Lm - PRINCIPAL),
         ((L1 == PRINCIPAL) & (L2 == PRINCIPAL)) * 1.0][n]
    p = np.zeros(128); F = np.zeros(128)
    for (a, b, r1, r2), pr in np.ndenumerate(term):
        s = a + 5 * b + 25 * r1 + 50 * r2; p[s] = pr; F[s] = f[a, b, r1, r2]
    A = QuantumCircuit(8); A.append(StatePreparation(np.sqrt(p / p.sum())), range(7))
    A.append(UCRYGate(list(2 * np.arcsin(np.sqrt(F)))), [7] + list(range(7)))
    S0 = QuantumCircuit(8); S0.x(range(8)); S0.h(7); S0.mcx(list(range(7)), 7); S0.h(7); S0.x(range(8))
    Q = QuantumCircuit(8); Q.z(7); Q.compose(A.inverse(), inplace=True); Q.compose(S0, inplace=True); Q.compose(A, inplace=True)
    B = ["cx", "rz", "sx", "x"]; At = transpile(A, basis_gates=B, optimization_level=3); Qt = transpile(Q, basis_gates=B, optimization_level=3)
    psi = Statevector(At).data; U = Operator(Qt).data; out = np.empty(kmax + 1)
    for k in range(kmax + 1):
        out[k] = float(np.sum(np.abs(psi[128:]) ** 2)); psi = U @ psi
    return out, float(p @ F)

def is_probs(sc, n, lam, kmax):
    from adb_model import PathSampler, losses, PRINCIPAL
    S = PathSampler(sc); p = S.annual; idx = np.array(list(itertools.product(range(100), repeat=3)))
    F = S._path_targets(idx).astype(float); L1, L2 = losses(sc); Lm = (L1 + L2).max(); F[:, 0] /= Lm; F[:, 3] /= (Lm - PRINCIPAL)
    t = p * S.L; t = t / t.sum(); q = (1 - lam) * p + lam * t
    P = np.prod(p[idx], axis=1); Qp = np.prod(q[idx], axis=1); f = F[:, n]; m = f > 0
    w = np.zeros_like(P); w[m] = P[m] / Qp[m]; W = float((f * w).max()); g = np.clip(f * w / W, 0, 1)
    G = np.zeros((128, 128, 128)); G[:100, :100, :100] = g.reshape(100, 100, 100)
    c, s = np.sqrt(1 - G), np.sqrt(G)
    sq = np.zeros(128); sq[:100] = np.sqrt(q); v = -sq.copy(); v[0] += 1.0; nv = np.linalg.norm(v)
    v = v / nv if nv > 1e-15 else None                                   # Householder: U e0 = sqrt(q), U = U^T = U^-1
    def H(x):
        if v is None: return x
        for ax in range(3):
            sh = [1, 1, 1, 1]; sh[ax] = 128
            x = x - 2 * np.expand_dims(np.tensordot(x, v, axes=([ax], [0])), ax) * v.reshape(sh)
        return x
    def R(x, sign):
        b0, b1 = x[..., 0].copy(), x[..., 1].copy()
        x[..., 0] = c * b0 - sign * s * b1; x[..., 1] = sign * s * b0 + c * b1; return x
    x = np.zeros((128, 128, 128, 2)); x[0, 0, 0, 0] = 1.0; x = R(H(x), +1)
    out = np.empty(kmax + 1)
    for k in range(kmax + 1):
        out[k] = float(np.sum(x[..., 1] ** 2))
        if k == kmax: break
        x[..., 1] *= -1; x = H(R(x, -1)); x[0, 0, 0, 0] *= -1; x = R(H(x), +1)
    return out, float((Qp * f * w).sum() / W)

CACHE = {}
def PROB(k):
    g = globals(); scn = [nm for nm, s in g["SCENARIOS"].items() if s is g["sc"]][0]; n = g["n"]
    if MODE == "is":
        lam = g["lam"]; kmax = (g["B"] // 64 - 1) // 2; key = (scn, n, lam, kmax)
        if key not in CACHE: CACHE[key] = is_probs(g["sc"], n, lam, kmax)
    else:
        key = (scn, n)
        if key not in CACHE: CACHE[key] = plain_probs(g["sc"], n)
    pr, a = CACHE[key]
    if key not in DEV.setdefault("seen", set()):
        th = math.asin(math.sqrt(a)); law = np.sin((2 * np.arange(len(pr)) + 1) * th) ** 2
        DEV["max"] = max(DEV["max"], float(np.abs(pr - law).max())); DEV["kmax"] = max(DEV["kmax"], len(pr) - 1); DEV["cells"] += 1; DEV["seen"].add(key)
    return float(pr[k])

def patch(src):
    src = src.replace("math.sin((2 * k + 1) * th_a) ** 2", "PROB(k)").replace("[math.sin((2 * k + 1) * th) ** 2 for k in ks]", "[PROB(k) for k in ks]")
    assert "PROB(k)" in src
    return src

print(f"# full-depth circuit replay ({MODE}): shots drawn from statevector circuit probabilities at every depth")
if MODE == "plain-mlae": exec(patch(open("quantum_per_query25.py").read()))
elif MODE == "plain-iqae": exec(patch(open("quantum_iqae25.py").read()))
else:
    head = patch(open("quantum_iqae25.py").read()).split('print(f"R = ')[0]; exec(head)
    body = open("quantum_is25.py").read().replace('src = open("quantum_iqae25.py").read(); exec(src.split(\'print(f"R = \')[0])', "")
    assert "exec(src" not in body; exec(body)
print(f"\n# circuits simulated: {DEV['cells']} (cell, depth range) sets; depths 0..{DEV['kmax']}; "
      f"max |P_circuit(k) - sin^2((2k+1) theta)| over all depths: {DEV['max']:.1e}")

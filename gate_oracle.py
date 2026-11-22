"""
Gate-level payout oracle for the ADB two-country bond (proposal Sections 2.3, 3.2, 4.1).

quantum_qae.py verifies the Grover iterate on a 21-qubit statevector with the payout oracle modelled as an ideal phase
mask.  This script builds the oracle as an explicit reversible circuit of X, CX and CCX (Toffoli) gates and checks it
exhaustively: for every one of the 100^3 three-year paths of valid annual states, the objective qubit equals the
target indicator, every ancilla returns to zero and the data registers are unchanged.  A reversible circuit of
classical gates acts on basis states as a permutation, so this check on all basis paths is a complete verification of
the oracle unitary; with the loader amplitudes it also reproduces the exact target probabilities.

Encoding (24 data qubits): each year carries one annual state as fields a (3 bits, Kyrgyz EQ quarter steps 0..4),
b (3 bits, Tajik EQ steps), r1, r2 (rain flags).  Oracle: ripple-carry adders (Cuccaro et al. 2004) accumulate the
three years' steps into 4-bit registers SA, SB; cap flags fa = [SA >= 4], fb; rain flags by OR; then the target:
  joint_attach    (SA > 0 or R1) and (SB > 0 or R2)
  both_exhausted  fa and R1 and fb and R2                     (each bond pays its full USD 80m)
  loss_exceeds    L > 80m  <=>  s >= 5 or (s >= 4 and R1 and R2),  s = min(SA,4) + min(SB,4)   (units of USD 2.5m: 7s + 4r > 32)
The compute part is run, the flag is copied to the objective, and the compute part is run backwards.
Counts: CCX and CX gates and depth of the oracle; two-qubit gates with each CCX as 6 CX; T gates with each CCX as 7 T
(4 T with measurement-based uncomputation, Gidney 2018).  Loader: one annual register of 8 qubits with real
amplitudes, as a tree of uniformly controlled Ry rotations (Mottonen et al. 2005): at most 2^8 - 2 = 254 CX per year
(a construction bound, not a transpiled count).  Run: python3 gate_oracle.py > gate_oracle.txt
"""
import numpy as np
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, targets_from_distribution, PRINCIPAL

class Circuit:
    def __init__(self): self.gates = []; self.n = 0; self.names = {}
    def reg(self, name, k):
        q = list(range(self.n, self.n + k)); self.n += k; self.names[name] = q; return q
    def x(self, t): self.gates.append(("x", t))
    def cx(self, c, t): self.gates.append(("cx", c, t))
    def ccx(self, c1, c2, t): self.gates.append(("ccx", c1, c2, t))
    def run(self, bits, gates=None):
        for g in (self.gates if gates is None else gates):
            if g[0] == "x": bits[g[1]] = ~bits[g[1]]
            elif g[0] == "cx": bits[g[2]] = bits[g[2]] ^ bits[g[1]]
            else: bits[g[3]] = bits[g[3]] ^ (bits[g[1]] & bits[g[2]])
    def counts(self, gates=None):
        gates = self.gates if gates is None else gates; level = [0] * self.n; depth2 = [0] * self.n
        for g in gates:
            qs = g[1:]; d = max(level[q] for q in qs) + 1
            for q in qs: level[q] = d
            if g[0] != "x":                                  # depth in entangling layers only
                e = max(depth2[q] for q in qs) + 1
                for q in qs: depth2[q] = e
        c = {k: sum(1 for g in gates if g[0] == k) for k in ("x", "cx", "ccx")}
        return dict(**c, depth=max(level), depth_entangling=max(depth2), two_qubit=c["cx"] + 6 * c["ccx"], T=7 * c["ccx"], T_mbu=4 * c["ccx"])

def add(C, a, b, c0):
    """b += a (mod 2^len), Cuccaro ripple-carry; a, b little-endian, equal length; c0 a clean ancilla."""
    maj = lambda c, y, x: (C.cx(x, y), C.cx(x, c), C.ccx(c, y, x))
    uma = lambda c, y, x: (C.ccx(c, y, x), C.cx(x, c), C.cx(c, y))
    cs = [c0] + a[:-1]
    for c, y, x in zip(cs, b, a): maj(c, y, x)
    for c, y, x in reversed(list(zip(cs, b, a))): uma(c, y, x)

def mcx(C, ctrl, t, anc):
    """t ^= AND(ctrl), Toffoli ladder on clean ancillas (compute, copy, uncompute)."""
    if len(ctrl) == 1: C.cx(ctrl[0], t); return
    if len(ctrl) == 2: C.ccx(ctrl[0], ctrl[1], t); return
    lad = [(ctrl[0], ctrl[1], anc[0])] + [(ctrl[k + 2], anc[k], anc[k + 1]) for k in range(len(ctrl) - 3)]
    for g in lad: C.ccx(*g)
    C.ccx(ctrl[-1], anc[len(ctrl) - 3], t)
    for g in reversed(lad): C.ccx(*g)

def OR(C, ins, t, anc):
    """t ^= OR(ins)  (t clean)."""
    for q in ins: C.x(q)
    mcx(C, ins, t, anc); C.x(t)
    for q in ins: C.x(q)

def build(target):
    C = Circuit()
    yr = [dict(a=C.reg(f"a{t}", 3), b=C.reg(f"b{t}", 3), r1=C.reg(f"r1_{t}", 1)[0], r2=C.reg(f"r2_{t}", 1)[0]) for t in range(3)]
    z = C.reg("z", 1)[0]; c0 = C.reg("c0", 1)[0]; SA = C.reg("SA", 4); SB = C.reg("SB", 4)
    fa, fb, R1, R2 = (C.reg(n, 1)[0] for n in ("fa", "fb", "R1", "R2")); anc = C.reg("anc", 4); w = C.reg("w", 9); obj = C.reg("obj", 1)[0]
    for t in range(3):
        add(C, yr[t]["a"] + [z], SA, c0); add(C, yr[t]["b"] + [z], SB, c0)
    OR(C, SA[2:], fa, anc); OR(C, SB[2:], fb, anc)
    OR(C, [y["r1"] for y in yr], R1, anc); OR(C, [y["r2"] for y in yr], R2, anc)
    if target == "joint_attach":
        OR(C, SA + [R1], w[0], anc); OR(C, SB + [R2], w[1], anc); flag = [w[0], w[1]]
    elif target == "both_exhausted":
        flag = [fa, R1, fb, R2]
    else:                                                    # loss_exceeds
        Ap, Bp = [w[0], w[1], fa, z], [w[2], w[3], fb, w[4]]  # min(S, 4): low bits kept only below the cap; z, w[4] = 0 pads
        for S, f, lo in ((SA, fa, Ap), (SB, fb, Bp)):
            for j in (0, 1): C.x(f); C.ccx(S[j], f, lo[j]); C.x(f)
        add(C, Ap, Bp, c0)                                   # Bp = s = A' + B' (0..8), written over fb and w[4]
        OR(C, Bp[:2], w[5], anc); C.ccx(Bp[2], w[5], w[6])   # w[6] = [5 <= s <= 7]
        OR(C, [w[6], Bp[3]], w[7], anc)                      # w[7] = [s >= 5]
        C.x(w[5]); C.ccx(Bp[2], w[5], w[8]); C.x(w[5])       # w[8] = [s = 4]
        flag = None
    compute = list(C.gates)
    if flag is None:
        C.cx(w[7], obj); mcx(C, [w[8], R1, R2], obj, anc)    # the two cases are disjoint, so XOR is OR
    else:
        mcx(C, flag, obj, anc)
    C.gates += list(reversed(compute))                       # X, CX, CCX are self-inverse
    return C, yr, obj

def indicator(sc, target, A, B, R1, R2):
    L1 = sc["eq_lim"] * A / 4 + sc["rain_lim"] * R1; L2 = sc["eq_lim"] * B / 4 + sc["rain_lim"] * R2
    return {"joint_attach": (L1 > 0) & (L2 > 0), "loss_exceeds": (L1 + L2) > PRINCIPAL,
            "both_exhausted": (L1 == PRINCIPAL) & (L2 == PRINCIPAL)}[target]

if __name__ == "__main__":
    sc = SCENARIOS["adb-base"]; ann = annual_state_distribution(sc)                 # [a, b, r1, r2]
    st = np.array([(a, b, r1, r2) for a in range(5) for b in range(5) for r1 in range(2) for r2 in range(2)])
    p1 = np.array([ann[tuple(s)] for s in st]); I = np.indices((100, 100, 100)).reshape(3, -1)
    prob = p1[I[0]] * p1[I[1]] * p1[I[2]]; F = st[I]                                 # [year, path, field]
    exact = dict(zip(("joint_attach", "loss_exceeds", "both_exhausted"), targets_from_distribution(term_distribution(ann), sc)[[1, 2, 4]]))
    print("Gate-level payout oracle, ADB two-country bond (adb-base): X / CX / CCX circuit, checked on all 100^3 = 1,000,000 valid paths")
    print(f"{'target':15s} {'qubits':>6s} {'CCX':>5s} {'CX':>5s} {'X':>4s} {'depth':>6s} {'2q gates (CCX=6CX)':>19s} {'T (7/CCX)':>9s} {'T (4/CCX)':>9s} | "
          f"{'indicator':>9s} {'ancillas':>8s} {'data':>5s} | {'amplitude a':>12s} {'exact':>12s} {'rel. diff':>9s}")
    for target in ("joint_attach", "loss_exceeds", "both_exhausted"):
        C, yr, obj = build(target); bits = [np.zeros(prob.size, bool) for _ in range(C.n)]
        for t in range(3):
            for j in range(3): bits[yr[t]["a"][j]] = (F[t, :, 0] >> j & 1).astype(bool); bits[yr[t]["b"][j]] = (F[t, :, 1] >> j & 1).astype(bool)
            bits[yr[t]["r1"]] = F[t, :, 2].astype(bool); bits[yr[t]["r2"]] = F[t, :, 3].astype(bool)
        start = [b.copy() for b in bits]; C.run(bits)
        A = np.minimum(F[:, :, 0].sum(0), 4); B = np.minimum(F[:, :, 1].sum(0), 4); R1 = np.minimum(F[:, :, 2].sum(0), 1); R2 = np.minimum(F[:, :, 3].sum(0), 1)
        ind = indicator(sc, target, A, B, R1, R2); data = [q for y in yr for q in y["a"] + y["b"] + [y["r1"], y["r2"]]]
        ok_ind = bool((bits[obj] == ind).all()); ok_data = all((bits[q] == start[q]).all() for q in data)
        ok_anc = all(not bits[q].any() for q in range(C.n) if q not in data and q != obj)
        a = float(prob[bits[obj]].sum()); k = C.counts()
        print(f"{target:15s} {C.n:6d} {k['ccx']:5d} {k['cx']:5d} {k['x']:4d} {k['depth']:6d} {k['two_qubit']:19d} {k['T']:9d} {k['T_mbu']:9d} | "
              f"{'ok' if ok_ind else 'FAIL':>9s} {'clean' if ok_anc else 'FAIL':>8s} {'same' if ok_data else 'FAIL':>5s} | {a:12.6e} {exact[target]:12.6e} {abs(a / exact[target] - 1):9.1e}")
    nq = 24; refl = 2 * (nq - 2) + 1                                               # reflection about |0..0>: one 24-control Toffoli ladder
    print(f"\nLoader: 3 annual registers of 8 qubits, real amplitudes, uniformly controlled Ry tree: at most {2 ** 8 - 2} CX each (construction bound).")
    print(f"Reflection about zero on {nq} data qubits: {refl} CCX on a clean-ancilla ladder ({6 * refl} two-qubit gates).")
    for target in ("joint_attach", "loss_exceeds", "both_exhausted"):
        k = build(target)[0].counts(); tot = k["two_qubit"] + 2 * 3 * (2 ** 8 - 2) + 6 * refl
        print(f"Grover iterate, {target}: oracle {k['two_qubit']} + loaders and inverses {2 * 3 * (2 ** 8 - 2)} + reflection {6 * refl} = {tot} two-qubit gates (upper bound, before any optimisation)")

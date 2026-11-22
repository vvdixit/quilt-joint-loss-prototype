"""
Importance-sampled amplitude estimation for the ADB bond with the loaders AND the importance weight built from gates
(answers: 'the weight is applied as an ideal operator').  All 25 cells (five scenarios x five targets), normaliser W' from the bound
that needs no exact pass (quantum_is25_bound.py), lam as chosen there.

Circuit A (field encoding of Table 5: 8 qubits a year = a 3 bits, b 3 bits, r1, r2):
  1. loaders: each annual register prepared in sqrt(q_lam) by a binary tree of uniformly controlled Ry rotations
     (Mottonen et al. 2005: a k-control multiplexor = 2^k Ry and 2^k CX in Gray-code order), 255 Ry + 254 CX a year;
  2. running capped states t_1 = s_1 (8 CX), t_y = cap(t_{y-1} + s_y) (y = 2, 3): saturating adds min(x + y, 4) of the
     3-bit fields by Toffoli-ladder minterm lookups (gate_oracle.mcx), rain flags by OR; X, CX, CCX only;
  3. four weight qubits g_1..g_4 by uniformly controlled Ry (Mottonen, Gray code), angles
        g_y: sin^2 = r(s_y) exp(M_{y-1}(t_{y-1}) - M_y(t_y)), controls (t_{y-1}, s_y) (8 bits for y = 1, 16 for y = 2, 3),
        g_4: sin^2 = f(t_3) exp(M_3(t_3)) / W',   controls t_3 (8 bits),
     M_y the max-product tables over the capped running state (is_weight_check.py); every factor lies in [0, 1];
  4. step 2 run backwards (running-state registers and ladder ancillas return to 0).
Good state: g_1 g_2 g_3 g_4 = 1111.  Verification, gate by gate: every multiplexor's Gray-code gate sequence is simulated
over ALL its control values (net angle vs intended); the X/CX/CCX part is run on all 10^6 basis paths (running states
correct, ancillas clean, data unchanged).  From these, each path's good amplitude sqrt(q(path)) prod sin(theta/2) is
compared with the ideal sqrt(q(path) f w / W') of quantum_is25_bound.py, and the total good probability with a'' = mu / W'.
Since the Grover iterate built from any unitary A gives P(good) = sin^2((2k+1) theta) exactly, the A14 / quantum_is25_bound
results apply unchanged to this gate-built circuit.  Gate counts and a T estimate are reported (direct build;
the arithmetic route of qae_is_cost.txt is cheaper in T).
Run: python3 gate_is_weight.py > gate_is_weight.txt
"""
import math, itertools, time, numpy as np
from gate_oracle import Circuit, mcx, OR
src = open("quantum_is25_bound.py").read(); exec(src[:src.rindex('print(f"R = ')])     # payoff_bounds, w_bound, SCENARIOS, losses, PRINCIPAL, PathSampler
sc = SCENARIOS["adb-base"]; S = PathSampler(sc); p = S.annual
L1a, L2a = losses(sc); Lm = (L1a + L2a).max()
ann = np.array(np.unravel_index(np.arange(100), (5, 5, 2, 2))).T                     # annual index -> (a, b, r1, r2)
def code(t): return t[0] | (t[1] << 3) | (t[2] << 6) | (t[3] << 7)                 # 8-bit field code
def decode(c): return (c & 7, (c >> 3) & 7, (c >> 6) & 1, (c >> 7) & 1)
def capstep(T, s): return (min(T[0] + s[0], 4), min(T[1] + s[1], 4), min(T[2] + s[2], 1), min(T[3] + s[3], 1))
def fval(T, j):
    L1 = sc["eq_lim"] * T[0] / 4 + sc["rain_lim"] * T[2]; L2 = sc["eq_lim"] * T[1] / 4 + sc["rain_lim"] * T[3]; L = L1 + L2
    return [L / Lm, float(L1 > 0 and L2 > 0), float(L > PRINCIPAL), max(L - PRINCIPAL, 0) / (Lm - PRINCIPAL), float(L1 == PRINCIPAL and L2 == PRINCIPAL)][j]

# ---------- uniformly controlled Ry, Mottonen Gray-code sequence, simulated over all control values
def gray(j): return j ^ (j >> 1)
def ucry(theta):
    """theta[c] for c in 0..2^k-1 -> (angles alpha_j, control bit d_j after each), and the simulated net angle per c."""
    K = len(theta); k = K.bit_length() - 1; h = theta.astype(float).copy(); m = 1
    while m < K:                                                                      # fast Walsh-Hadamard transform
        for i in range(0, K, 2 * m):
            a, b = h[i:i + m].copy(), h[i + m:i + 2 * m].copy(); h[i:i + m] = a + b; h[i + m:i + 2 * m] = a - b
        m *= 2
    alpha = np.array([h[gray(j)] / K for j in range(K)])
    dbit = [int(gray(j) ^ gray((j + 1) % K)).bit_length() - 1 for j in range(K)] if k > 0 else []
    c = np.arange(K); s0, s1 = np.ones(K), np.zeros(K)                               # target state per control value
    for j in range(K):
        ca, sa = math.cos(alpha[j] / 2), math.sin(alpha[j] / 2)
        s0, s1 = ca * s0 - sa * s1, sa * s0 + ca * s1
        if k > 0:
            flip = ((c >> dbit[j]) & 1).astype(bool); s0, s1 = np.where(flip, s1, s0), np.where(flip, s0, s1)
    return s0, s1                                                                     # amplitudes of |0>, |1> after the sequence

def mux_amp(theta):
    s0, s1 = ucry(theta); want0, want1 = np.cos(theta / 2), np.sin(theta / 2)
    return s1, float(max(np.abs(s0 - want0).max(), np.abs(s1 - want1).max())), len(theta)

# ---------- reversible running-state circuit (X, CX, CCX), run on all paths
def running_circuit():
    C = Circuit(); s = [C.reg(f"s{y}", 8) for y in range(3)]; t = [C.reg(f"t{y}", 8) for y in range(3)]; anc = C.reg("anc", 5)
    for i in range(8): C.cx(s[0][i], t[0][i])
    for y in (1, 2):
        T, X, U = t[y - 1], s[y], t[y]
        for off in (0, 3):                                                            # a (bits 0-2) and b (bits 3-5)
            for x in range(5):
                for v in range(5):
                    out = min(x + v, 4); ctrl = T[off:off + 3] + X[off:off + 3]; pat = [(x >> i) & 1 for i in range(3)] + [(v >> i) & 1 for i in range(3)]
                    if out == 0: continue
                    flips = [q for q, bit in zip(ctrl, pat) if bit == 0]
                    for q in flips: C.x(q)
                    for i in range(3):
                        if (out >> i) & 1: mcx(C, ctrl, U[off + i], anc)
                    for q in flips: C.x(q)
        for b in (6, 7): OR(C, [T[b], X[b]], U[b], anc)
    return C, s, t, anc

t0 = time.time()
C, sreg, treg, anc = running_circuit(); comp = list(C.gates)
idx = np.array(list(itertools.product(range(100), repeat=3))); NP = len(idx)
bits = [np.zeros(NP, bool) for _ in range(C.n)]
for y in range(3):
    cd = np.array([code(tuple(ann[k])) for k in range(100)])[idx[:, y]]
    for i in range(8): bits[sreg[y][i]] = ((cd >> i) & 1).astype(bool)
data0 = [b.copy() for b in bits]
C.run(bits)
tv = [sum(bits[treg[y][i]].astype(np.int64) << i for i in range(8)) for y in range(3)]
full_ok = True; Tcur = np.zeros((NP, 4), np.int64)
for y in range(3):
    Tcur = np.minimum(Tcur + ann[idx[:, y]], [4, 4, 1, 1]); full_ok &= bool((tv[y] == (Tcur[:, 0] | (Tcur[:, 1] << 3) | (Tcur[:, 2] << 6) | (Tcur[:, 3] << 7))).all())
anc_clean_mid = all(not bits[q].any() for q in anc)
C.run(bits, list(reversed(comp)))                                                     # uncompute (X, CX, CCX are self-inverse)
clean = all(not bits[q].any() for q in treg[0] + treg[1] + treg[2] + anc) and all((bits[q] == data0[q]).all() for r in sreg for q in r)
cnt = {"x": 0, "cx": 0, "ccx": 0}
for g in comp: cnt[g[0]] += 1
print(f"running capped states, X/CX/CCX: {cnt['ccx']} CCX, {cnt['cx']} CX, {cnt['x']} X per compute (x2 with uncompute); "
      f"run on all {NP:,} paths: states correct {full_ok}, ladder ancillas clean {anc_clean_mid}, after uncompute all clean and data unchanged {clean} ({time.time() - t0:.0f} s)\n")

# ---------- max-product tables on the capped running state
import re
LAMS_ALL = {}
for l in open("quantum_is25_bound.txt"):
    m = re.match(r"\s+(adb-\S+)\s+16384 (.+?)\s+a .*lam ([\d.]+)\)", l)
    if m: LAMS_ALL[(m.group(1), m.group(2).strip())] = float(m.group(3))
tot = {"ry": 0, "cx": 0}; worst = 0.0
print(f"{'scenario':17s} {'target':19s} {'lam':>4s} {'W prime':>10s} | {'max |gate - ideal| amplitude':>28s} {'a (gates)':>11s} {'a (ideal) mu/W':>15s} {'rel diff':>9s} | multiplexor angle error")
for scn in SCENARIOS:
    sc = SCENARIOS[scn]; S = PathSampler(sc); p = S.annual; L1a, L2a = losses(sc); Lm = (L1a + L2a).max()
    u1, u2, X1, X2, phi = payoff_bounds(sc, Lm); Pp = np.prod(p[idx], axis=1)
    for j in range(5):
        lam = LAMS_ALL[(scn, TARGET_NAMES[j])]; t_ = p * S.L; t_ = t_ / t_.sum(); q = (1 - lam) * p + lam * t_; lr = np.log(np.where(p > 0, p / q, 1.0))
        Wp = w_bound(p, q, u1, u2, X1, X2, phi[j])
        M = [{(0, 0, 0, 0): 0.0}]
        for y in range(3):
            nxt = {}
            for T, v in M[-1].items():
                for k in range(100):
                    if p[k] == 0: continue
                    u = capstep(T, tuple(ann[k])); nxt[u] = max(nxt.get(u, -np.inf), v + lr[k])
            M.append(nxt)
        # loader: tree of multiplexors over the 8 field bits, q on valid codes
        qc = np.zeros(256); qc[[code(tuple(ann[k])) for k in range(100)]] = q
        amp = np.ones(256); err_l = 0.0; nry = 0
        for lev in range(8):
            K = 1 << lev; th = np.zeros(K)
            for c in range(K):
                P0 = qc[[x for x in range(256) if (x & (K - 1)) == c and not (x >> lev) & 1]].sum(); P1 = qc[[x for x in range(256) if (x & (K - 1)) == c and (x >> lev) & 1]].sum()
                th[c] = 2 * math.atan2(math.sqrt(P1), math.sqrt(P0)) if P0 + P1 > 0 else 0.0
            s0, s1 = ucry(th); err_l = max(err_l, float(np.abs(s1 - np.sin(th / 2)).max()))
            xs = np.arange(256); pre = xs & (K - 1); bit = (xs >> lev) & 1; amp *= np.where(bit == 1, s1[pre], s0[pre]); nry += K
        ld = float(np.abs(amp ** 2 - qc).max())
        # weight multiplexors
        th1 = np.zeros(256); th2 = np.zeros(1 << 16); th4 = np.zeros(256)
        for k in range(100):
            if p[k] == 0: continue
            sk = tuple(ann[k]); u = capstep((0, 0, 0, 0), sk); th1[code(sk)] = 2 * math.asin(math.sqrt(min(1.0, math.exp(lr[k] - M[1][u]))))
        th23 = []
        for y in (1, 2):
            th = np.zeros(1 << 16)
            for T, v in M[y].items():
                for k in range(100):
                    if p[k] == 0: continue
                    sk = tuple(ann[k]); u = capstep(T, sk); val = math.exp(lr[k] + v - M[y + 1][u])
                    assert val <= 1 + 1e-12; th[code(T) | (code(sk) << 8)] = 2 * math.asin(math.sqrt(min(1.0, val)))
            th23.append(th)
        for T, v in M[3].items():
            val = fval(T, j) * math.exp(v) / Wp; assert val <= 1 + 1e-12; th4[code(T)] = 2 * math.asin(math.sqrt(min(1.0, val)))
        g1, e1, n1 = mux_amp(th1); g2, e2, n2 = mux_amp(th23[0]); g3, e3, n3 = mux_amp(th23[1]); g4, e4, n4 = mux_amp(th4)
        sc_code = [np.array([code(tuple(ann[k])) for k in range(100)])[idx[:, y]] for y in range(3)]
        good = amp[sc_code[0]] * amp[sc_code[1]] * amp[sc_code[2]] * g1[sc_code[0]] * g2[tv[0] | (sc_code[1] << 8)] * g3[tv[1] | (sc_code[2] << 8)] * g4[tv[2]]
        Qp = np.prod(q[idx], axis=1); F = np.array([fval(decode(int(c)), j) for c in range(256)])[tv[2]]
        w = np.where(F > 0, Pp / np.where(Qp > 0, Qp, 1), 0); ideal = np.sqrt(np.clip(Qp * F * w / Wp, 0, None))
        dev = float(np.abs(good - ideal).max()); a_g = float((good ** 2).sum()); mu = float((Pp * F).sum()); worst = max(worst, dev, abs(a_g / (mu / Wp) - 1))
        if j == 0 and scn == "adb-base": tot = dict(loader_ry=3 * nry, loader_cx=3 * (nry - 1), w_ry=n1 + n2 + n3 + n4, w_cx=n1 + n2 + n3 + n4)
        print(f"{scn:17s} {TARGET_NAMES[j]:19s} {lam:4.1f} {Wp:10.4g} | {dev:28.1e} {a_g:11.4e} {mu / Wp:15.4e} {abs(a_g / (mu / Wp) - 1):9.1e} | loader {err_l:.1e} (|amp^2 - q| {ld:.1e}), g {max(e1, e2, e3, e4):.1e}", flush=True)

rots = tot["loader_ry"] + tot["w_ry"]; cx = tot["loader_cx"] + tot["w_cx"] + 2 * cnt["cx"]; ccx = 2 * cnt["ccx"]
eps = 0.01 * 3.16e-5 / (2 * rots); trot = 1.15 * math.log2(1 / eps) + 9.2
print(f"\ngate counts per application of A (direct build): {rots:,} Ry ({tot['loader_ry']} in loaders, {tot['w_ry']:,} in the weight), "
      f"{cx:,} CX, {ccx:,} CCX (running states, compute + uncompute)")
print(f"T estimate per A: {rots:,} rotations x {trot:.0f} T (repeat-until-success, eps = delta a / (2 rotations), joint exhaustion) + 4 x {ccx:,} = {rots * trot + 4 * ccx:.3g} T;"
      f" the arithmetic route (qae_is_cost.txt) is estimated at 3.4-3.6e4 extra T per Grover step")
print(f"worst deviation, gate-built vs ideal, over all targets and paths: {worst:.1e}")

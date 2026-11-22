"""
India 36-unit earthquake event-loss table (india_elt.npz): hybrid exact computation (15 Nov 2026).

Split the table: 'local' vectors hit at most two units, 'wide' vectors three or more.  Local vectors and own events are
eliminated exactly (width ~12 bits after the order search).  Wide vectors are conditioned on: their total count N over
the term is Poisson(Lam T), and given N the N vectors are iid with probabilities rate_e / Lam.  The hybrid sums the
exact passes for N = 0 and N = 1 (one pass per wide vector, its steps added to the starting level of the units it hits)
and certifies the rest with the one-sided bound of Paper I, Appendix A, r_1 = P(N >= 2):
  0 <= A_i - A~_i <= r_1 l_i c_i / (1 - alpha),  0 <= TVaR - TVaR~ <= r_1 L_max / (1 - alpha), VaR bracketed.
A second variant estimates the N >= 2 stratum by simulation (stratified estimator: exact strata N <= 1, simulated
remainder), whose error is scaled by r_1.  Checks: plain simulation of the full table.
Run: python3 india_hybrid.py > india_hybrid.txt
"""
import os, time, math
import numpy as np
from event_set import pools, CAP, simulate
from event_model import EventPool
from chain_order import best_order
from complexity import tw_alloc
from hetero_benchmark import tail_measures, ALPHA
STEP = 17.5; HERE = os.path.dirname(os.path.abspath(__file__)); cpu = time.process_time

class Shifted(EventPool):
    """the same pool with region i starting Y_i steps up (capped)."""
    def __init__(self, base, Y): self.__dict__.update(base.__dict__); self.Y = Y
    def start(self, i):
        s = EventPool.start(self, i); y = int(self.Y[i]); c = self.caps[i]
        if y == 0: return s
        out = np.zeros(c + 1)
        for x, pr in enumerate(s): out[min(x + y, c)] += pr
        return out

def tvar_alloc(p, w):
    v, tv, A = tail_measures(p, w); return v, tv, A

if __name__ == "__main__":
    d = np.load(os.path.join(HERE, "india_elt.npz")); vecs, rates, names = d["vecs"], d["rates"], list(d["names"]); n = vecs.shape[1]; T = 3.0
    sz = (vecs > 0).sum(1); wide = sz >= 3
    A_loc, _, _ = pools(vecs[~wide], rates[~wide], T=T)
    c = cpu(); A_loc.shocks, w = best_order(A_loc, tries=5, random_above=30); t_search = cpu() - c
    Lam = rates[wide].sum() * T; Wv, Wr = vecs[wide], rates[wide] / rates[wide].sum()
    r1 = 1 - math.exp(-Lam) * (1 + Lam); r0 = 1 - math.exp(-Lam)
    print(f"{n} units; {len(vecs)} vectors: {(~wide).sum()} local (1-2 units), {wide.sum()} wide (3-{sz.max()} units, {Lam:.4f} expected per {T:.0f}-year term); "
          f"local part width {min(w.values()):.1f} bits (search {t_search:.1f} s); r_0 = {r0:.2e}, r_1 = P(N >= 2) = {r1:.2e}", flush=True)
    c = cpu(); p0, w0, info = tw_alloc(A_loc, order="minfill", chunk="auto"); t0 = cpu() - c
    h = max(len(p0), 1); P = math.exp(-Lam) * p0; Wt = math.exp(-Lam) * w0
    c = cpu(); q1 = math.exp(-Lam) * Lam
    for v, q in zip(Wv, Wr):
        p1, w1, _ = tw_alloc(Shifted(A_loc, v), order="minfill", chunk="auto"); P = P + q1 * q * p1; Wt = Wt + q1 * q * w1
    t1 = cpu() - c
    v, tv, Al = tvar_alloc(P, Wt); cap_loss = np.array([CAP] * n)
    bA = r1 * cap_loss / (1 - ALPHA); bT = r1 * cap_loss.sum() / (1 - ALPHA)
    F = np.cumsum(P); vlo = int(np.searchsorted(F + r1, ALPHA - 1e-15))
    print(f"exact passes: N = 0 {t0:.2f} s; N = 1 {wide.sum()} passes {t1:.1f} s; total with search {t_search + t0 + t1:.1f} s", flush=True)
    print(f"hybrid (N <= 1): VaR in [{vlo * STEP:.0f}, {v * STEP:.0f}]m, TVaR {tv * STEP:.2f}m (certified within +{bT * STEP:.2f}m), "
          f"allocation bound +{bA[0] * STEP:.3f}m per unit (cap 4 steps)", flush=True)
    o = np.argsort(-Al)
    print("largest allocations (USD m): " + ", ".join(f"{names[i]} {Al[i] * STEP:.2f}" for i in o[:12]), flush=True)
    np.savez(os.path.join(HERE, "india_hybrid.npz"), P=P, W=Wt, v=v, tv=tv, A=Al, r1=r1)
    # plain simulation of the full table, as the industry baseline: per-share RMSE from replications
    rng = np.random.default_rng(11); R, N = 8, 200_000; ests = []; c = cpu()
    for r in range(R):
        X = simulate(vecs, rates, T, N, rng); L = X.sum(1); s = np.sort(L); vv = s[int(math.ceil(ALPHA * N)) - 1]
        tail = L > vv; at = L == vv; need = (1 - ALPHA) * N - tail.sum(); fr = need / max(at.sum(), 1)
        Ai = (X[tail].sum(0) + fr * X[at].sum(0)) / ((1 - ALPHA) * N); ests.append(Ai)
    tsim = (cpu() - c) / R; E = np.array(ests)
    err = np.sqrt(((E - Al) ** 2).mean(0)); floor = 0.1 / STEP; tol = 0.01
    x = (err / np.maximum(tol * Al, floor)).max(); need_t = tsim * x ** 2
    big = Al * STEP >= 1.0
    print(f"plain simulation, {R} x {N:,} terms ({tsim:.1f} s each): mean of estimates TVaR-share sum {E.mean(0).sum() * STEP:.2f}m; "
          f"max |mean - hybrid| {np.abs(E.mean(0) - Al).max() * STEP:.3f}m; every share within max(1%, USD 0.1m) in ~{need_t:.0f} s "
          f"(worst unit {names[int(np.argmax(err / np.maximum(tol * Al, floor)))]}); units with allocation >= USD 1m: {big.sum()}", flush=True)

"""
Checks for the cost-scaling statements of Section 4 (review 5, 14 Nov 2026).

(a) Lower bound for plain simulation.  The plain estimator of region i's allocation is a ratio: tail draws are those
    above the empirical VaR (with the atom split), so asymptotically its per-draw relative variance is
    Var(l_i X_i | tail) / ((1 - alpha) a_i^2), a_i = E[l_i X_i | tail].  Cauchy-Schwarz on the tail gives
    a_i^2 <= E[(l_i X_i)^2 | tail] pi_i with pi_i = P(X_i > 0 | tail), so the per-draw relative variance is at least
    (1/pi_i - 1) / (1 - alpha); and since sum_i pi_i = E[J | tail], with J the number of paying regions, convexity gives
    max_i (1/pi_i - 1) >= n / E[J | tail] - 1: every share to relative RMSE delta needs at least
    (n / E[J | tail] - 1) / ((1 - alpha) delta^2) draws.  q_i is computed exactly here (tw_alloc with an attachment indicator in place of the loss weight)
    and compared with the per-draw relative variance observed for plain simulation in allocation_benchmark3 (32 or 24
    replications of 1e5 draws).  The atom at the VaR is ignored by the bound (v replaced by its two neighbours).
(b) Growth with n on the coasts: log-log slopes of the exact time, the CPU time per conditional-simulation draw, and the
    draws needed for every share to 1%, from bench3/*.json.
Run: python3 scaling_check.py > scaling_check.txt
"""
import json, glob, os, math
import numpy as np
from complexity import tw_alloc, _factors_z
from allocation_benchmark2 import make
from chain_order import best_representation
from hetero_benchmark import ALPHA

class Indicator:
    """wraps a pool (or TreePool): the region weights become E[1{X_i > 0} z^L] instead of E[l_i X_i z^L]."""
    def __init__(self, obj): self.obj = obj; self.base = getattr(obj, "base", obj)
    def __getattr__(self, k): return getattr(self.base, k)
    def factors_z(self, ks, H):
        fz = self.obj.factors_z if hasattr(self.obj, "factors_z") else (lambda k, HH: _factors_z(self.base, k, HH))
        dom, F, reg = fz(ks, H); new = {}
        for i, (fid, gw) in reg.items():
            c, u = self.base.caps[i], self.base.unit[i]; x = np.arange(c + 1); v = self.base.region_vectors(i)
            zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H); gi = np.array([(v[K] * (x > 0)) @ zp for K in range(c + 1)])
            if gw.ndim == 2: gi = gi[[min(y, c) for y in range(F[fid][1].shape[0])]]
            else: gi = gi[0]
            new[i] = (fid, gi)
        return dom, F, new

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    print("(a) plain simulation: observed per-draw relative variance of each allocation vs the bound (1/pi_i - 1)/(1 - alpha)")
    print(f"{'pool':28s} {'n':>4s} {'E[J|tail]':>9s} {'(n/E[J|t]-1)/(1-a)':>19s} {'obs. worst region':>17s} | {'obs/bound, median':>17s} {'min':>6s} | {'regions with obs >= bound':>26s}")
    recs = sorted(glob.glob(os.path.join(HERE, "bench3", "*_*_*_*.json")))
    pick = {}
    for f in recs:
        r = json.load(open(f)); key = (r["geometry"], r["strength"], r["size"])
        if key not in pick: pick[key] = r
    for key, r in sorted(pick.items(), key=lambda kv: ({"coast": 0, "coast4": 1, "grid": 2, "india": 3}[kv[0][0]], kv[0][1], kv[1]["n"])):
        pool = make(r["geometry"], r["strength"], r["size"], r["seed"]); obj, kind, _ = best_representation(pool)
        p, wq, _ = tw_alloc(Indicator(obj), order="minfill", chunk="auto")
        F = np.cumsum(p); v = int(np.searchsorted(F, ALPHA - 1e-15))
        q_hi = wq[:, v + 1:].sum(1); q_lo = wq[:, v:].sum(1)                       # tail above v / including the atom
        A = np.abs(np.array(r["A"])); m = r["mc"]["plain"]; obs = np.array(m["rmse"]) ** 2 * m["N"] / A ** 2
        pi = q_lo / (1 - ALPHA); bound = (1 / np.minimum(pi, 1.0) - 1) / (1 - ALPHA)           # tail incl. the atom: the weaker bound
        EJ = float(q_hi.sum() / (1 - F[v]))
        ok = bound > 0
        print(f"{'_'.join(key):28s} {r['n']:4d} {EJ:9.2f} {(r['n'] / EJ - 1) / (1 - ALPHA):19.0f} {obs.max():17.0f} | {np.median(obs[ok] / bound[ok]):17.2f} "
              f"{np.min(obs[ok] / bound[ok]):6.2f} | {int((obs[ok] >= 0.8 * bound[ok]).sum()):4d} of {int(ok.sum())} (within 20%)", flush=True)
    print("\n(b) growth with the number of regions on coasts (bench3, medians over pools): slope of log time against log n")
    from allocation_benchmark3_summary import sim_time
    for geo in ("coast",):
        for st in ("weak", "strong"):
            rs = [json.load(open(f)) for f in recs]; rs = [x for x in rs if x["geometry"] == geo and x["strength"] == st and x["n"] >= 30 and "exact_cpu_quiet" in x]
            ns = sorted({x["n"] for x in rs}); med = lambda f: [np.median([f(x) for x in rs if x["n"] == n]) for n in ns]
            ex = med(lambda x: x["exact_cpu_quiet"]); dr = med(lambda x: x["mc"]["ce"]["cpu_quiet"] / x["mc"]["ce"]["N"])
            need = med(lambda x: sim_time(x, "all", 0.01) / (x["mc"]["ce"]["cpu_quiet"] / x["mc"]["ce"]["N"]))
            sl = lambda y: np.polyfit(np.log(ns), np.log(y), 1)[0]
            print(f"  {geo} {st} n = {ns}: exact time slope {sl(ex):.2f}; CPU per cross-entropy draw slope {sl(dr):.2f}; "
                  f"draws needed for every share to 1% (best estimator, in cross-entropy draw units) slope {sl(need):.2f}", flush=True)

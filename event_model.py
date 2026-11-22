"""
Exact elimination for event-set catastrophe pools (Paper I, Section 3, 'Event sets'): every shock type has its own hit
set, rate, per-region hit probability and per-region severity law.

A region's payout level is a chain over the shocks that can hit it.  Each event of shock type e moves region i with
probability h_ie by a draw from its own law w_ie (capped at c_i), so k events act on the region as T_ie^k with
T_ie = (1 - h_ie) I + h_ie M_ie, M_ie the capped one-event operator of w_ie.  All these matrices are polynomials in the
capped shift, so they commute and the chain can take the shocks in any order: region i's level after its j-th shock is
a chain variable y_ij, linked to y_i,j-1 and to the shock count k_e by the factor [T_ie^(k_e)](y_ij, y_i,j-1).
The shock counts are the only variables shared between regions, as in Theorem 3, so the cost is again exponential only
in the width of the shock geometry.

Counts: a fatal shock type (every hit region moves at every event: h_ie = 1 and w_ie has no zero step) needs only
k_e in {0, ..., c_e} with the last value lumped, exactly as in Theorem 2.  Any other shock type keeps its Poisson count
up to K_e, the smallest K with P(k_e > K) <= tol; the computed distribution is then exact up to a sub-probability
defect of total mass r = 1 - prod_e P(k_e <= K_e) <= sum_e P(k_e > K_e), a certified total-variation bound.  This
replaces the 2^|S_e| - 1 fatal shocks of Poisson marking (Lindskog & McNeil 2003, Proposition 4) by one count variable.

EventPool plugs into complexity.tw_alloc (loss pmf and every region's allocation weights in one forward-backward pass).
Validation against the dense generator: event_model_validate.txt (python3 event_model.py).
"""
import math, itertools
import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson

class EventPool:
    """caps[i], unit[i] (integer loss units per step), own[i] own-event rate with severity law sev[i] (steps 1..),
    shocks: list of dicts {"S": regions, "mu": rate, "hit": {i: h} (default 1), "sev": {i: law} (default sev[i])}.
    t = term in years.  tol = Poisson tail allowed per non-fatal shock type."""
    def __init__(self, caps, own, sev, shocks, t=3.0, unit=None, tol=1e-13):
        self.caps, self.own, self.t, self.n = list(caps), list(own), t, len(caps)
        self.unit = [1] * self.n if unit is None else [int(u) for u in unit]
        self.sev = [self._law(s, c) for s, c in zip(sev, caps)]
        self.shocks = []
        for sh in shocks:
            S = sorted(set(sh["S"])); hit = {i: float(sh.get("hit", {}).get(i, 1.0)) for i in S}
            law = {i: self._law(sh.get("sev", {}).get(i, self.sev[i]), self.caps[i]) for i in S}
            self.shocks.append(dict(S=S, mu=float(sh["mu"]), hit=hit, sev=law))
        self.tol = tol; self.residual = 0.0

    @staticmethod
    def _law(w, c):
        """severity law over steps 1..c (steps beyond c fold into c); a law with mass at step 0 is renormalised and its
        zero-step mass returned through the hit probability by the caller -- here laws are given over steps >= 1."""
        w = np.asarray(w, float); out = np.zeros(c)
        for k, p in enumerate(w, start=1): out[min(k, c) - 1] += p
        return out / out.sum()

    def op(self, i, law):                                     # capped one-event operator, column = from-state
        c = self.caps[i]; M = np.zeros((c + 1, c + 1))
        for x in range(c + 1):
            for k, w in enumerate(law, start=1): M[min(x + k, c), x] += w
        return M

    def start(self, i):                                       # level distribution of region i from its own events
        c = self.caps[i]; e0 = np.zeros(c + 1); e0[0] = 1
        return expm(self.t * self.own[i] * (self.op(i, self.sev[i]) - np.eye(c + 1))) @ e0

    def count_law(self, sh):
        """(pmf over the kept count values, fatal?, tail mass dropped)."""
        lam = self.t * sh["mu"]; fatal = all(sh["hit"][i] == 1.0 for i in sh["S"])
        if fatal:
            ce = max(self.caps[i] for i in sh["S"])
            pi = poisson.pmf(np.arange(ce), lam); return np.append(pi, max(0.0, 1 - pi.sum())), True, 0.0
        K = int(poisson.ppf(1 - self.tol, lam)) if lam > 0 else 0
        while poisson.sf(K, lam) > self.tol: K += 1
        return poisson.pmf(np.arange(K + 1), lam), False, float(poisson.sf(K, lam))

    def factors_z(self, ks, H):
        """complexity.tw_alloc's factor format: dom, [(vars, array, batched)], {region: (final factor id, weighted)}."""
        dom, F, reg = {}, [], {}; hits = {i: [] for i in range(self.n)}; keep = 1.0
        for e, sh in enumerate(self.shocks):
            if not sh["S"] or sh["mu"] <= 0: continue
            pi, fatal, tail = self.count_law(sh); keep *= 1 - tail
            dom[("k", e)] = len(pi); F.append(([("k", e)], pi, False))
            for i in sh["S"]: hits[i].append(e)
        self.residual = 1 - keep
        for i in range(self.n):
            c, u = self.caps[i], self.unit[i]; x = np.arange(c + 1)
            zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H)                    # [x, z] = z^(u x)
            prev = ("y", i, 0); dom[prev] = c + 1; F.append(([prev], self.start(i), False))
            for j, e in enumerate(hits[i], start=1):
                sh = self.shocks[e]; h = sh["hit"][i]
                T = (1 - h) * np.eye(c + 1) + h * self.op(i, sh["sev"][i]); ke = ("k", e)
                d = np.zeros((c + 1, dom[ke], c + 1)); P = np.eye(c + 1)
                for k in range(dom[ke]): d[:, k, :] = P.T; P = T @ P              # d[y_prev, k, y_next] = (T^k)[y_next, y_prev]
                a = ("y", i, j); dom[a] = c + 1; F.append(([prev, ke, a], d, False)); prev = a
            F.append(([prev], zp, True)); reg[i] = (len(F) - 1, zp * (u * x)[:, None])
        return dom, F, reg

# ---------------------------------------------------------------------------------------------------- dense check
def dense(pool):
    """loss pmf and allocation weights of an EventPool from the dense generator (no truncation): small pools only."""
    shape = [c + 1 for c in pool.caps]; N = int(np.prod(shape)); states = list(itertools.product(*[range(s) for s in shape]))
    idx = {s: k for k, s in enumerate(states)}; Q = np.zeros((N, N))
    for s in states:
        j = idx[s]
        for i in range(pool.n):
            for k, w in enumerate(pool.sev[i], start=1):
                y = list(s); y[i] = min(s[i] + k, pool.caps[i]); Q[idx[tuple(y)], j] += pool.own[i] * w
            Q[j, j] -= pool.own[i]
        for sh in pool.shocks:
            moves = []                                        # per hit region: list of (new level, prob)
            for i in sh["S"]:
                h = sh["hit"][i]; m = [(s[i], 1 - h)] if h < 1 else []
                m += [(min(s[i] + k, pool.caps[i]), h * w) for k, w in enumerate(sh["sev"][i], start=1)]
                moves.append(m)
            for combo in itertools.product(*moves):
                y = list(s); p = 1.0
                for i, (lv, pr) in zip(sh["S"], combo): y[i] = lv; p *= pr
                Q[idx[tuple(y)], j] += sh["mu"] * p
            Q[j, j] -= sh["mu"]
    pv = expm(pool.t * Q)[:, 0]; u = np.array(pool.unit); h = int(sum(c * w for c, w in zip(pool.caps, u))) + 1
    p = np.zeros(h); W = np.zeros((pool.n, h))
    for s, pr in zip(states, pv):
        L = int(np.dot(u, s)); p[L] += pr; W[:, L] += pr * u * np.array(s)
    return p, W

if __name__ == "__main__":
    from complexity import Pool, tw_alloc
    rng = np.random.default_rng(11); worst_f = worst_g = worst_b = 0.0; ok = True
    print("1. fatal shocks with the regions' own severity laws: EventPool against complexity.Pool (same model)")
    for trial in range(20):
        n = int(rng.integers(3, 7)); caps = [int(rng.choice([1, 2, 3, 4])) for _ in range(n)]; unit = list(rng.integers(1, 4, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.3, n))
        sh = [sorted(rng.choice(n, int(rng.integers(1, min(n, 3) + 1)), replace=False).tolist()) for _ in range(int(rng.integers(1, 6)))]
        mus = rng.uniform(0.02, 0.3, len(sh))
        P1 = Pool(caps, own, sev, list(zip(sh, mus)), t=3.0, unit=unit)
        P2 = EventPool(caps, own, sev, [dict(S=S, mu=m) for S, m in zip(sh, mus)], t=3.0, unit=unit)
        a, wa, _ = tw_alloc(P1, order="minfill"); b, wb, _ = tw_alloc(P2, order="minfill")
        worst_f = max(worst_f, np.abs(a - b).max(), np.abs(wa - wb).max())
    print(f"   max absolute difference in loss pmf and allocation weights: {worst_f:.1e}")
    print("2. shock-specific severity laws, partial footprints (hit probabilities < 1): EventPool against the dense generator")
    for trial in range(25):
        n = int(rng.integers(2, 5)); caps = [int(rng.choice([1, 2, 3])) for _ in range(n)]; unit = list(rng.integers(1, 4, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.3, n)); shocks = []
        for _ in range(int(rng.integers(1, 5))):
            S = sorted(rng.choice(n, int(rng.integers(1, n + 1)), replace=False).tolist())
            hit = {i: float(rng.choice([1.0, rng.uniform(0.2, 0.9)])) for i in S}
            law = {i: rng.dirichlet(np.ones(caps[i])) for i in S}
            shocks.append(dict(S=S, mu=float(rng.uniform(0.05, 0.6)), hit=hit, sev=law))
        P = EventPool(caps, own, sev, shocks, t=3.0, unit=unit, tol=1e-13)
        a, wa, _ = tw_alloc(P, order="minfill"); b, wb = dense(P)
        err = max(np.abs(a - b).max(), np.abs(wa - wb).max())
        worst_g = max(worst_g, err); ok &= err <= P.residual * max(1, max(c * u for c, u in zip(caps, unit))) + 1e-13
    print(f"   max absolute difference: {worst_g:.1e} (truncation tolerance 1e-13 per non-fatal shock type); within the certified bound: {ok}")
    print("3. certified truncation bound at a loose tolerance (1e-4 per shock type)")
    for trial in range(10):
        n = 3; caps = [2, 3, 2]; unit = [1, 2, 1]; sev = [rng.dirichlet(np.ones(c)) for c in caps]
        shocks = [dict(S=[0, 1, 2], mu=0.8, hit={0: 0.5, 1: 0.7, 2: 0.3}), dict(S=[1, 2], mu=0.5, hit={1: 0.6, 2: 0.9})]
        P = EventPool(caps, [0.1, 0.2, 0.1], sev, shocks, t=3.0, unit=unit, tol=1e-4)
        a, wa, _ = tw_alloc(P, order="minfill"); b, wb = dense(P)
        worst_b = max(worst_b, (b - a).sum() / P.residual)
        assert (b - a >= -1e-14).all() and (b - a).sum() <= P.residual + 1e-14
    print(f"   computed pmf never exceeds the true one, and its missing mass is at most the residual (largest ratio {worst_b:.2f})")

def plan_event(pool, order="minfill"):
    """largest table (entries) the elimination of an EventPool builds, without the loss axis: dry run."""
    from complexity import _eliminate, _eliminate_minfill
    dom, F, _ = pool.factors_z(np.zeros(1), 2)
    return (_eliminate_minfill if order == "minfill" else _eliminate)(dom, {k: set(f[0]) for k, f in enumerate(F)})

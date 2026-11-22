"""
Tree combination (tree_combine.plan_tree) for event-loss tables (15 Nov 2026).  An ELT shock type e is a payout vector
v_e (steps per hit region, >= 1, so every type is fatal): k_e events add min(k_e v_ei, c_i) steps to region i, and a
region's level is min(own-event level + sum_e k_e v_ei, c_i).  Capped addition is associative and commutative, so the
region's sum can be built in any binary tree; plan_tree chooses it by a dry run of the elimination.  Leaf piece
l_ei = min(k_e v_ei, c_i) is tied to k_e by a 0/1 factor; merges are 3-variable capped-addition factors; the region's
final factor carries its own-event level law shifted by the shock steps.  Validated against EventPool (chain) on random
small ELTs: python3 elt_tree.py
"""
import math
import numpy as np
from tree_combine import plan_tree

class _Shape:                                   # what plan_tree needs
    def __init__(self, n, caps, shocks, t): self.n, self.caps, self.shocks, self.t = n, caps, shocks, t

class ELTTree:
    def __init__(self, epool):
        """epool: event_model.EventPool whose shocks all have hit 1 and point-mass laws (an ELT); own events as in epool."""
        self.base = epool; self.n, self.caps, self.unit, self.t = epool.n, epool.caps, epool.unit, epool.t
        self.vec = []
        for sh in epool.shocks:
            self.vec.append({i: int(np.argmax(sh["sev"][i])) + 1 for i in sh["S"]})
            assert all(sh["hit"][i] == 1.0 and sh["sev"][i].max() == 1.0 for i in sh["S"])
        self.tree, self.plan_bits = plan_tree(_Shape(self.n, self.caps, [(sh["S"], sh["mu"]) for sh in epool.shocks], self.t))
        self.residual = 0.0
    def width(self):
        from complexity import _eliminate_minfill
        dom, F, _ = self.factors_z(np.zeros(1), 2)
        return math.log2(_eliminate_minfill(dom, {k: set(f[0]) for k, f in enumerate(F)}))
    def plan(self, H=2):
        """tw_alloc plan following the tree's own elimination order (as tree_combine.TreePool.plan)."""
        from tree_combine import eliminate_in_order
        dom, F, _ = self.factors_z(np.zeros(1), H); steps = []
        order = [("fp", i) if v[0] == "final" else v for v in self.tree["order"] for i in ([v[1]] if v[0] == "final" else [None])]
        order = [self.tree["final"][v[1]] if v[0] == "fp" else v for v in order]
        mx = eliminate_in_order(dom, {k: set(f[0]) for k, f in enumerate(F)}, order, lambda v, fids, nxt: steps.append((v, sorted(fids), nxt)))
        return dict(steps=steps, maxsize=mx), math.log2(mx)
    def factors_z(self, ks, H):
        T = self.tree; shocks = T["shocks"]; dom, F, reg = {}, [], {}
        for e, (S, mu) in enumerate(shocks):
            ce = max(self.caps[i] for i in S); lam = self.t * mu
            pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(ce)]; pi.append(1 - sum(pi))
            dom[("k", e)] = ce + 1; F.append(([("k", e)], np.array(pi), False))
        for i in range(self.n):
            c, u = self.caps[i], self.unit[i]; x = np.arange(c + 1); st = self.base.start(i)
            zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H)
            # g[Y] = sum_x st(x) z^(u min(x+Y, c)), Y = shock steps 0..c
            g = np.array([sum(st[xx] * zp[min(xx + Y, c)] for xx in x) for Y in range(c + 1)])
            gw = np.array([sum(st[xx] * u * min(xx + Y, c) * zp[min(xx + Y, c)] for xx in x) for Y in range(c + 1)])
            if i not in T["final"]: F.append(([], g[0], True)); reg[i] = (len(F) - 1, gw[0]); continue
            for e, (S, mu) in enumerate(shocks):
                if i in S:
                    l = ("l", e, i); dk = dom[("k", e)]; dom[l] = c + 1; d = np.zeros((dk, c + 1))
                    for k in range(dk): d[k, min(k * self.vec[e][i], c)] = 1
                    F.append(([("k", e), l], d, False))
            for a, b, par in T["merges"][i]:
                dom[par] = c + 1; d = np.zeros((dom[a], dom[b], c + 1))
                for y in range(dom[a]):
                    for z in range(dom[b]): d[y, z, min(y + z, c)] = 1
                F.append(([a, b, par], d, False))
            fp = T["final"][i]; F.append(([fp], g, True)); reg[i] = (len(F) - 1, gw)
        return dom, F, reg

if __name__ == "__main__":
    from event_model import EventPool
    from complexity import tw_alloc
    rng = np.random.default_rng(5); wl = wa = 0.0
    for trial in range(30):
        n = int(rng.integers(2, 7)); caps = [int(rng.choice([2, 3, 4])) for _ in range(n)]
        own = list(rng.uniform(0.0, 0.3, n)); sev = [rng.dirichlet(np.ones(c)) for c in caps]; shocks = []
        for _ in range(int(rng.integers(1, 9))):
            S = sorted(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False))
            shocks.append(dict(S=list(S), mu=float(rng.uniform(0.01, 0.3)), sev={i: np.eye(caps[i])[int(rng.integers(0, caps[i]))] for i in S}))
        P = EventPool(caps, own, sev, shocks, t=3.0, unit=list(rng.integers(1, 4, n)))
        p0, w0, _ = tw_alloc(P, order="minfill", chunk="auto"); p1, w1, _ = tw_alloc(ELTTree(P), order="minfill", chunk="auto")
        wl = max(wl, float(np.abs(p0 - p1).max())); wa = max(wa, float(np.abs(w0 - w1).max()))
    print(f"ELT tree vs EventPool chain, 30 random ELTs (n 2-6, caps 2-4, 1-8 vectors): max abs. diff loss {wl:.1e}, allocation weights {wa:.1e}")

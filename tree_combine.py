"""
Tree-shaped combination of each region's shocks (14 Nov 2026).

complexity.tw_alloc builds a region's capped shock sum K_i = min(sum_e k_e, c_i) as a CHAIN of capped partial sums, in a
fixed order, so the decomposed factor graph (and its width) depends on that order (chain_order.py searches over it).  Here
the combination tree is chosen by the elimination itself, as in Zhang & Poole's (1996) heterogeneous factorisation (VE1):

 1. plan    a dry run of elimination on the region-shock incidence structure.  Variables are the shock counts k_e and the
            region sums K_i; a factor carries, for every region in its scope, one 'piece' (a partial sum of some of that
            region's shocks).  Eliminating k_e multiplies the factors that contain it, and every region with pieces in two or
            more of them gets a MERGE node (capped addition of those pieces).  K_i is eliminated only after all its shocks,
            when its remaining pieces are merged.  Vertices are chosen by min-fill on the incidence graph (k_e adjacent to
            K_i when e hits i; fill edges as elimination proceeds).
 2. build   the static factor graph that the plan implies: shock priors; for every (shock e, hit region i) a leaf piece
            l_ei = min(k_e, c_i) tied to k_e by a 0/1 factor; one 3-variable capped-addition factor per binary merge
            (piece_a, piece_b) -> parent; and each region's loss factor on its final piece.  It is eliminated in the plan's
            own order (eliminate_in_order), which reproduces the plan's tables.
 3. run     complexity.tw_alloc unchanged (min-fill on the static graph): loss pmf and every allocation weight in one
            forward-backward pass.  The model is unchanged; only the factorisation of each region's sum differs.

TreePool(pool) wraps a complexity.Pool and supplies factors_z (the hook tw_alloc already uses for event_model.EventPool).
Usage:  from tree_combine import TreePool;  p, w, info = tw_alloc(TreePool(pool), order="minfill", chunk="auto")
"""
import math, itertools
import numpy as np

def plan_tree(pool):
    """returns ({region: list of merges [(a, b, parent)] in order, final piece}, VE1 dry-run width in bits)."""
    n = pool.n; caps = pool.caps; shocks = [(list(S), mu) for S, mu in pool.shocks if len(S) > 0]
    dom = {}
    for e, (S, mu) in enumerate(shocks): dom[("k", e)] = max(caps[i] for i in S) + 1
    # factors: id -> (set of k vars, {region: piece})
    facs = {}; nid = 0
    for e, (S, mu) in enumerate(shocks):
        facs[nid] = ({("k", e)}, {i: ("l", e, i) for i in S}); nid += 1
    left = {i: 0 for i in range(n)}
    for S, mu in shocks:
        for i in S: left[i] += 1
    merges = {i: [] for i in range(n)}; final = {}; cnt = itertools.count(); order = []
    def scope(f): return facs[f][0] | {("K", i) for i in facs[f][1]}
    def vdom(v): return dom[v] if v[0] == "k" else caps[v[1]] + 1
    def merge(i, pieces):
        p = pieces[0]
        for q in pieces[1:]:
            par = ("p", i, next(cnt)); merges[i].append((p, q, par)); p = par
        return p
    var2f = {}
    for f in facs:
        for v in scope(f): var2f.setdefault(v, set()).add(f)
    adj = {v: set().union(*[scope(f) for f in var2f[v]]) - {v} for v in var2f}
    mx = 1
    while var2f:
        ok = [v for v in var2f if v[0] == "k" or left[v[1]] == 0]
        fill = lambda v: sum(1 for a, b in itertools.combinations(adj[v], 2) if b not in adj[a])
        v = min(ok, key=lambda u: (fill(u), math.prod(vdom(w) for w in adj[u] | {u}), str(u)))
        mx = max(mx, math.prod(vdom(w) for w in adj[v] | {v}))
        fids = sorted(var2f.pop(v)); ks = set().union(*[facs[f][0] for f in fids]) - {v}
        regs = {}
        for f in fids:
            for i, pc in facs[f][1].items(): regs.setdefault(i, []).append(pc)
        newp = {}
        for i, pcs in regs.items():
            m0 = len(merges[i]); pc = merge(i, pcs) if len(pcs) > 1 else pcs[0]
            for a, b, par in merges[i][m0:]:                      # static order: consumed intermediate pieces go first
                order += [a, b]
            if v == ("K", i): final[i] = pc; order.append(("final", i))   # region summed out: its pieces are complete
            else: newp[i] = pc
        if v[0] == "k": order.append(v)
        for f in fids:
            for u in scope(f):
                if u != v and u in var2f: var2f[u].discard(f)
            del facs[f]
        facs[nid] = (ks, newp)
        for u in scope(nid): var2f[u].add(nid)
        nid += 1
        for a in adj[v]: adj[a] |= adj[v] - {a}; adj[a].discard(v)
        del adj[v]
        if v[0] == "k":
            for i in shocks[v[1]][0]: left[i] -= 1
    return dict(merges=merges, final=final, shocks=shocks, order=order), math.log2(mx)

def eliminate_in_order(dom, scopes, order, on_eliminate=None):
    """variable elimination in a given order (variables not listed go last, by min-fill); same interface as
    complexity._eliminate_minfill, so its steps can be handed to tw_alloc as a plan."""
    from complexity import _eliminate_minfill
    var2f = {}
    for fid, sc in scopes.items():
        for v in sc: var2f.setdefault(v, set()).add(fid)
    maxsize, nxt = 1, (max(scopes) + 1 if scopes else 0)
    for v in order:
        if v not in var2f: continue
        fids = var2f.pop(v); merged = set().union(*[scopes[f] for f in fids])
        maxsize = max(maxsize, math.prod(dom[w] for w in merged)); merged -= {v}
        if on_eliminate: on_eliminate(v, fids, nxt)
        for f in fids:
            for u in scopes[f]:
                if u != v: var2f[u].discard(f)
            del scopes[f]
        scopes[nxt] = merged
        for u in merged: var2f[u].add(nxt)
        nxt += 1
    rest = {k: v for k, v in scopes.items()}
    if any(rest.values()):
        m2 = _eliminate_minfill(dom, rest, on_eliminate); maxsize = max(maxsize, m2)
        scopes.clear(); scopes.update(rest)
    return maxsize

class TreePool:
    """a complexity.Pool whose regional shock sums are combined in the tree found by plan_tree.  leaves='piece': each
    (shock, region) pair gets its own capped leaf variable; leaves='count': the shock count itself is the leaf."""
    def __init__(self, pool, leaves="count"):
        self.base = pool; self.leaves = leaves; self.tree, self.plan_bits = plan_tree(pool)
        if leaves == "count":                                        # rename leaf pieces back to the counts
            ren = lambda x: ("k", x[1]) if x[0] == "l" else x
            self.tree["merges"] = {i: [(ren(a), ren(b), p) for a, b, p in m] for i, m in self.tree["merges"].items()}
            self.tree["final"] = {i: ren(x) for i, x in self.tree["final"].items()}
    def __getattr__(self, k): return getattr(self.base, k)
    def width(self):
        """dry-run width (bits) of min-fill elimination on the static factor graph."""
        from complexity import _eliminate_minfill
        dom, F, _ = self.factors_z(np.zeros(1), 2)
        return math.log2(_eliminate_minfill(dom, {k: set(f[0]) for k, f in enumerate(F)}))
    def plan(self, H=2):
        """tw_alloc plan (elimination steps) following the tree's own elimination order; returns (plan, width bits)."""
        dom, F, _ = self.factors_z(np.zeros(1), H); steps = []
        order = [("fp", i) if v[0] == "final" else v for v in self.tree["order"] for i in ([v[1]] if v[0] == "final" else [None])]
        order = [self.tree["final"][v[1]] if v[0] == "fp" else v for v in order]
        mx = eliminate_in_order(dom, {k: set(f[0]) for k, f in enumerate(F)}, order, lambda v, fids, nxt: steps.append((v, sorted(fids), nxt)))
        return dict(steps=steps, maxsize=mx), math.log2(mx)
    def factors_z(self, ks, H):
        pool = self.base; T = self.tree; shocks = T["shocks"]; dom, F, reg = {}, [], {}
        for e, (S, mu) in enumerate(shocks):
            ce = max(pool.caps[i] for i in S); lam = pool.t * mu
            if getattr(pool, "binary", False): ce = 1; pi = [math.exp(-lam), 1 - math.exp(-lam)]
            else: pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(ce)]; pi.append(1 - sum(pi))
            dom[("k", e)] = ce + 1; F.append(([("k", e)], np.array(pi), False))
        for i in range(pool.n):
            c, u = pool.caps[i], pool.unit[i]; v = pool.region_vectors(i); x = np.arange(c + 1)
            zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H)
            g = np.array([v[K] @ zp for K in range(c + 1)]); gw = np.array([(v[K] * u * x) @ zp for K in range(c + 1)])
            if i not in T["final"]: F.append(([], g[0], True)); reg[i] = (len(F) - 1, gw[0]); continue
            for e, (S, mu) in enumerate(shocks):                  # leaf piece = this shock's count, capped at c_i
                if i in S and self.leaves == "piece":
                    l = ("l", e, i); dk = dom[("k", e)]; dom[l] = min(dk, c + 1); d = np.zeros((dk, dom[l]))
                    for k in range(dk): d[k, min(k, c)] = 1
                    F.append(([("k", e), l], d, False))
            for a, b, par in T["merges"][i]:
                dom[par] = c + 1; d = np.zeros((dom[a], dom[b], c + 1))
                for y in range(dom[a]):
                    for z in range(dom[b]): d[y, z, min(y + z, c)] = 1
                F.append(([a, b, par], d, False))
            fp = T["final"][i]; idx = [min(y, c) for y in range(dom[fp])]
            F.append(([fp], g[idx], True)); reg[i] = (len(F) - 1, gw[idx])
        return dom, F, reg

if __name__ == "__main__":
    import time
    from complexity import Pool, tw_alloc, dense, dense_targets
    rng = np.random.default_rng(11); wl = wa = 0
    for trial in range(40):
        n = int(rng.integers(2, 6)); caps = [int(rng.choice([1, 2, 3])) for _ in range(n)]; unit = list(rng.integers(1, 5, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.4, n))
        shocks = [(sorted(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False)), rng.uniform(0.02, 0.3)) for _ in range(int(rng.integers(0, 7)))]
        pool = Pool(caps, own, sev, shocks, t=3.0, unit=unit); dt = dense_targets(pool, dense(pool)); tp = TreePool(pool, leaves=["count", "piece"][trial % 2]); pp, ww, _ = tw_alloc(tp, order="minfill")
        wl = max(wl, float(np.max(np.abs(pp - dt["loss"])))); wa = max(wa, float(np.max(np.abs(ww - dt["alloc"]))))
    print(f"tree combination vs dense, 40 random pools (caps 1-3, units 1-4, 0-6 shocks of 1-n regions): max abs. diff loss {wl:.1e}, allocation weights {wa:.1e}")

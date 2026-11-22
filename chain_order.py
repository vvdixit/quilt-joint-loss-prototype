"""
Order in which each region accumulates its shocks (review 5, 14 Nov 2026).

The exact pass (complexity.tw_alloc) writes a region hit by several shocks as a chain of capped partial sums, taken in
the order in which the shocks are listed in the pool.  The model does not depend on that order, but the factor graph
does, and so does the width that min-fill elimination reaches on it: on a coast with footprints of 2 to 4 regions,
listing all pairs, then all triples, then all quadruples gives 24.8 bits; listing the shocks by position gives 11.6.

best_order(pool) tries a few listings and returns the one with the smallest dry-run width (largest table of min-fill
elimination).  Candidates: as built; sorted by first region; sorted by a min-fill elimination order of the region
graph (regions adjacent when they share a shock); and, only when the best of those still exceeds `random_above` bits,
`tries` random listings.  The search is a dry run on the factor scopes: no table is built.  Its CPU time counts as part
of the exact method wherever timings are reported.
"""
import math, itertools
import numpy as np
from complexity import _factors, _eliminate_minfill

def members(s):
    """regions hit by a shock: complexity.Pool shocks are (S, mu), event_model.EventPool shocks are dicts with key 'S'."""
    return s["S"] if isinstance(s, dict) else s[0]

def width(pool, shocks):
    """dry-run width in bits (log2 of the largest table) of min-fill elimination with the shocks listed as given."""
    old = pool.shocks; pool.shocks = shocks
    try:
        if hasattr(pool, "factors_z"): dom, F, _ = pool.factors_z(np.zeros(1), 2)          # event_model.EventPool
        else: dom, F, _ = _factors(pool, "all")
    finally: pool.shocks = old
    return math.log2(_eliminate_minfill(dom, {k: set(f[0]) for k, f in enumerate(F)}))

def region_order(n, sets):
    """min-fill elimination order of the region graph; returns position of each region."""
    adj = {i: set() for i in range(n)}
    for S in sets:
        for a, b in itertools.combinations(S, 2): adj[a].add(b); adj[b].add(a)
    pos = {}
    while adj:
        fill = lambda v: sum(1 for a, b in itertools.combinations(adj[v], 2) if b not in adj[a])
        v = min(adj, key=lambda u: (fill(u), len(adj[u]), u))
        for a in adj[v]: adj[a] |= adj[v] - {a}; adj[a].discard(v)
        del adj[v]; pos[v] = len(pos)
    return pos

def best_order(pool, tries=20, random_above=16.0, seed=0):
    """returns (shock list in the best order found, dict of candidate widths in bits)."""
    sh = list(pool.shocks); pos = region_order(pool.n, [members(s) for s in sh])
    cands = {"as built": sh, "by position": sorted(sh, key=lambda s: (min(members(s)), max(members(s)))),
             "region min-fill": sorted(sh, key=lambda s: sorted(pos[i] for i in members(s)))}
    w = {k: width(pool, v) for k, v in cands.items()}
    if min(w.values()) > random_above:
        rng = np.random.default_rng(seed)
        for t in range(tries):
            k = f"random {t}"; cands[k] = [sh[j] for j in rng.permutation(len(sh))]; w[k] = width(pool, cands[k])
    b = min(w, key=w.get)
    return cands[b], w

def reorder(pool, **kw):
    """reorders pool.shocks in place to the best listing found; returns the candidate widths."""
    pool.shocks, w = best_order(pool, **kw); return w

def best_representation(pool, **kw):
    """the narrowest factorisation of the regional shock sums among chains in several orders (best_order) and trees chosen
    by the elimination (tree_combine.TreePool, count and piece leaves), by dry-run width.  Reorders pool.shocks in place to
    the best chain order and returns (object to hand to complexity.tw_alloc, its kind, dict of candidate widths in bits)."""
    from tree_combine import TreePool
    w = reorder(pool, **kw); bits = {"chain " + k: v for k, v in w.items()}
    cands = {"chain": (pool, min(w.values()))}
    for leaves in ("count", "piece"):
        tp = TreePool(pool, leaves); b = tp.width(); bits["tree " + leaves] = b; cands["tree " + leaves] = (tp, b)
    kind = min(cands, key=lambda k: cands[k][1])
    return cands[kind][0], kind, bits

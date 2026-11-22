"""
Combined paper: the tractable and the hard side of joint-tail computation for common-shock pools.

tw_solve  exact targets by variable elimination over capped shock counts.  Shock e is replaced by its capped count
          k_e in {0..c_e}, c_e = max cap over S_e (exact for fatal shocks: M_i^k = E for k >= c_i).  Given the counts
          the regions are independent, and region i depends on its counts only through K_i = min(sum_{e ni i} k_e, c_i),
          built as a chain of capped partial sums.  Cost is exponential only in the width of the elimination order,
          i.e. in the treewidth of the shock interaction graph; it is linear in n for local shocks.
tw_alloc  the loss pmf and every region's allocation weights E[unit_i X_i 1{L = s}] in one forward-backward pass of
          the same elimination, with the loss axis carried as a generating function at roots of unity.
dense     exp(tG) on the full lattice, for validation (n <= 5).
Binary pools (Section 4): caps 1, fatal shocks, no own events.  Shocks on the vertices of a graph, regions on its
edges: P(all exhausted) = prod_v p_v * Z_hardcore(G, (1 - p_v)/p_v).  Pairwise shocks (shocks on edges, regions on
vertices): P(all exhausted) = weighted edge-cover sum.
"""
import itertools, math, time
import numpy as np
from scipy.linalg import expm
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply

class Pool:
    """caps[i]; own[i] own-event rate; sev[i][k-1] = P(an event moves region i by k steps), k = 1..caps[i];
    shocks = list of (hit set, rate); fatal, independent severities; term t years; unit[i] = loss units paid per step
    (integer; the 'loss' target is the distribution of L = sum_i unit[i] X_i)."""
    def __init__(self, caps, own, sev, shocks, t=3.0, binary=False, unit=None, init=None):
        self.caps, self.own, self.t, self.binary = list(caps), list(own), t, binary   # binary: each shock occurs at most once
        self.unit = [1] * len(caps) if unit is None else [int(u) for u in unit]
        self.init = init                                  # optional starting level distribution per region (default: level 0)
        self.sev = [np.asarray(s, float) for s in sev]
        self.shocks = [(tuple(sorted(S)), float(mu)) for S, mu in shocks]
        self.n = len(caps)

    def M(self, i):                                       # capped one-event operator, column = from-state
        c = self.caps[i]; M = np.zeros((c + 1, c + 1))
        for x in range(c + 1):
            for k, w in enumerate(self.sev[i], start=1): M[min(x + k, c), x] += w
        return M

    def region_vectors(self, i):                          # v_i(K) = A_i M_i^K e_0, K = 0..c_i
        c = self.caps[i]; M = self.M(i); A = expm(self.t * self.own[i] * (M - np.eye(c + 1)))
        e0 = np.zeros(c + 1); e0[0] = 1
        if self.init is not None: e0 = np.asarray(self.init[i], float)
        return [A @ np.linalg.matrix_power(M, K) @ e0 for K in range(c + 1)]

def mark_nonfatal(S, mu, hit):
    """a non-fatal shock on S at rate mu, which moves region i (by its own severity law) with probability hit[i] at each
    event and leaves it unmoved otherwise, is by Poisson marking the superposition of independent FATAL shocks, one per
    non-empty subset T of S, at rate mu * prod_{i in T} hit[i] * prod_{i in S - T} (1 - hit[i])."""
    out = []
    for r in range(1, len(S) + 1):
        for T in itertools.combinations(S, r):
            rate = mu * math.prod(hit[i] if i in T else 1 - hit[i] for i in S)
            if rate > 0: out.append((list(T), rate))
    return out

def _expand(vars_, A, allv, dom):
    perm = sorted(range(len(vars_)), key=lambda j: allv.index(vars_[j]))
    A = A.transpose(perm + [A.ndim - 1])
    shape = [dom[v] if v in vars_ else 1 for v in allv] + [A.shape[-1]]
    return A.reshape(shape)

def _mul(f, g, dom, kcap=None):
    (vf, A), (vg, B) = f, g
    allv = vf + [v for v in vg if v not in vf]
    A2, B2 = _expand(vf, A, allv, dom), _expand(vg, B, allv, dom)
    if A2.shape[-1] == 1 or B2.shape[-1] == 1: return allv, A2 * B2
    if A2.shape[-1] > B2.shape[-1]: A2, B2 = B2, A2
    La, Lb = A2.shape[-1], B2.shape[-1]
    out = np.zeros(np.broadcast_shapes(A2.shape[:-1], B2.shape[:-1]) + (La + Lb - 1,))
    for a in range(La): out[..., a:a + Lb] += A2[..., a:a + 1] * B2
    if kcap is not None and out.shape[-1] > kcap + 1:                      # saturating counter: '>= kcap' bucket
        out[..., kcap] = out[..., kcap:].sum(-1); out = out[..., :kcap + 1]
    return allv, out

def _loss_vec(v, c, u, weighted):
    """region vector on the loss axis: mass v[x] at loss u*x (times u*x when weighted, for E[L_i 1{L = s}])."""
    out = np.zeros(c * u + 1)
    for x in range(c + 1): out[x * u] = v[x] * (u * x if weighted else 1.0)
    return out

def _factors(pool, target, kcap=None, weight=None):
    """target 'all' (P all exhausted), 'count' (distribution of #exhausted) or 'loss' (distribution of
    L = sum_i unit_i X_i).  weight = j (with 'loss'): returns w_j(s) = E[unit_j X_j 1{L = s}] instead."""
    dom, F = {}, []
    hits = {i: [] for i in range(pool.n)}
    for e, (S, mu) in enumerate(pool.shocks):
        if not S: continue                                                    # hits nobody: no effect on any target
        ce = max(pool.caps[i] for i in S); lam = pool.t * mu
        if getattr(pool, "binary", False):                                    # occurs at most once: P(occurs) = 1 - e^-lam
            ce = 1; pi = [math.exp(-lam), 1 - math.exp(-lam)]
        else:
            pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(ce)]; pi.append(1 - sum(pi))
        dom[("k", e)] = ce + 1; F.append(([("k", e)], np.array(pi)[:, None]))
        for i in S: hits[i].append(e)
    const = np.ones(1)
    for i in range(pool.n):
        c = pool.caps[i]; v = pool.region_vectors(i)
        g = np.array([[v[K][c]] if target == "all" else [1 - v[K][c], v[K][c]] if target == "count"
                      else _loss_vec(v[K], c, pool.unit[i], weight == i) for K in range(c + 1)])   # [K, count axis]
        E = hits[i]
        if not E: const = _mul(([], const), ([], g[0]), dom, kcap)[1]; continue
        prev = ("k", E[0]); pdom = dom[prev]
        if pdom > c + 1:                                                      # cap the first count at c_i
            a = ("s", i, 0); dom[a] = c + 1; d = np.zeros((pdom, c + 1, 1))
            for k in range(pdom): d[k, min(k, c), 0] = 1
            F.append(([prev, a], d)); prev = a
        for j, e in enumerate(E[1:], start=1):
            a = ("s", i, j); dom[a] = c + 1; ke = ("k", e); d = np.zeros((dom[prev], dom[ke], c + 1, 1))
            for x in range(dom[prev]):
                for k in range(dom[ke]): d[x, k, min(x + k, c), 0] = 1
            F.append(([prev, ke, a], d)); prev = a
        gi = np.zeros((dom[prev], g.shape[1]))
        for x in range(dom[prev]): gi[x] = g[min(x, c)]
        F.append(([prev], gi))
    return dom, F, const

def _eliminate(dom, scopes, on_eliminate=None):
    """greedy elimination (smallest resulting factor first) with a variable -> factor index and a lazy heap, so
    each step touches only the factors of the eliminated variable.  scopes: dict id -> set of variables."""
    import heapq
    var2f = {}
    for fid, sc in scopes.items():
        for v in sc: var2f.setdefault(v, set()).add(fid)
    def cost(v): return math.prod(dom[u] for u in set().union(*[scopes[f] for f in var2f[v]]))
    heap = [(cost(v), v) for v in var2f]; heapq.heapify(heap); done, maxsize, nxt = set(), 1, (max(scopes) + 1 if scopes else 0)
    while heap:
        c, v = heapq.heappop(heap)
        if v in done: continue
        cv = cost(v)
        if cv != c: heapq.heappush(heap, (cv, v)); continue
        maxsize = max(maxsize, cv); fids = var2f.pop(v); merged = set().union(*[scopes[f] for f in fids]) - {v}
        if on_eliminate: on_eliminate(v, fids, nxt)
        for f in fids:
            for u in scopes[f]:
                if u != v: var2f[u].discard(f)
            del scopes[f]
        scopes[nxt] = merged
        for u in merged: var2f[u].add(nxt)
        done.add(v); nxt += 1
        for u in merged: heapq.heappush(heap, (cost(u), u))
    return maxsize

def tw_solve(pool, target="all", kcap=None, order="greedy", weight=None):
    """kcap: with target 'count', saturate the counter at kcap, so the result is P(0), ..., P(kcap-1), P(>= kcap)
    and a fixed-threshold tail costs linear time (Corollary 2).  weight = j with target 'loss': E[unit_j X_j 1{L = s}]."""
    t0 = time.perf_counter(); dom, F, const = _factors(pool, target, kcap, weight)
    facs = {k: f for k, f in enumerate(F)}; scopes = {k: set(f[0]) for k, f in facs.items()}
    def step(v, fids, nxt):
        prod = facs.pop(min(fids))
        for f in sorted(fids)[1:]: prod = _mul(prod, facs.pop(f), dom, kcap)
        vs, A = prod; ax = vs.index(v); facs[nxt] = (vs[:ax] + vs[ax + 1:], A.sum(axis=ax))
    maxsize = (_eliminate_minfill if order == "minfill" else _eliminate)(dom, scopes, step)
    res = ([], const)
    for f in facs.values(): res = _mul(res, f, dom, kcap)
    return res[1], dict(width=math.log(maxsize) / math.log(2), entries=maxsize, time=time.perf_counter() - t0)

def _eliminate_minfill(dom, scopes, on_eliminate=None):
    """min-fill elimination order (fewest new adjacencies), ties broken by the size of the resulting factor.  Scores are
    cached and recomputed only for the vertices within distance two of the eliminated one (14 Nov 2026; same order as
    before, complexity_v1_14nov.py, checked on the benchmark pools)."""
    var2f = {}
    for fid, sc in scopes.items():
        for v in sc: var2f.setdefault(v, set()).add(fid)
    nbrs = lambda v: set().union(*[scopes[f] for f in var2f[v]]) - {v}
    adj = {v: nbrs(v) for v in var2f}
    def fill(v):
        N = list(adj[v]); return sum(1 for a, b in itertools.combinations(N, 2) if b not in adj[a])
    done, maxsize, nxt = set(), 1, (max(scopes) + 1 if scopes else 0)
    score = lambda u: (fill(u), math.prod(dom[w] for w in adj[u] | {u}))
    key = {u: score(u) for u in var2f}                      # cached; only vertices within distance 2 of v change
    while len(done) < len(var2f) + len(done) and var2f:
        v = min(var2f, key=key.__getitem__)
        size = math.prod(dom[w] for w in adj[v] | {v}); maxsize = max(maxsize, size)
        fids = var2f.pop(v); merged = set().union(*[scopes[f] for f in fids]) - {v}
        if on_eliminate: on_eliminate(v, fids, nxt)
        for f in fids:
            for u in scopes[f]:
                if u != v: var2f[u].discard(f)
            del scopes[f]
        scopes[nxt] = merged
        for u in merged: var2f[u].add(nxt)
        for a in merged: adj[a] |= merged - {a}; adj[a].discard(v)
        del adj[v]; del key[v]; done.add(v); nxt += 1
        for u in merged.union(*[adj[a] for a in merged]):
            if u in key: key[u] = score(u)
    return maxsize

def plan(pool, target="all", order="greedy"):
    """dry run of the same elimination: the largest factor (entries) it would build, without computing."""
    dom, F, _ = _factors(pool, target)
    elim = _eliminate_minfill if order == "minfill" else _eliminate
    return elim(dom, {k: set(f[0]) for k, f in enumerate(F)})

def dense(pool):
    caps = pool.caps; shape = [c + 1 for c in caps]; N = math.prod(shape)
    idx = lambda x: int(np.ravel_multi_index(x, shape))
    Q = lil_matrix((N, N))
    for x in itertools.product(*[range(s) for s in shape]):
        j = idx(x)
        for i in range(pool.n):
            for k, w in enumerate(pool.sev[i], start=1):
                y = list(x); y[i] = min(x[i] + k, caps[i]); Q[idx(y), j] += pool.own[i] * w
            Q[j, j] -= pool.own[i]
        for S, mu in pool.shocks:
            for ks in itertools.product(*[range(1, len(pool.sev[i]) + 1) for i in S]):
                w = math.prod(pool.sev[i][k - 1] for i, k in zip(S, ks))
                y = list(x)
                for i, k in zip(S, ks): y[i] = min(x[i] + k, caps[i])
                Q[idx(y), j] += mu * w
            Q[j, j] -= mu
    p0 = np.zeros(N); p0[0] = 1
    return expm_multiply(Q.tocsc() * pool.t, p0).reshape(shape)

def dense_targets(pool, p):
    caps, u = pool.caps, pool.unit; h = sum(c * w for c, w in zip(caps, u)) + 1
    out = dict(all=p[tuple(caps)], count=np.zeros(pool.n + 1), loss=np.zeros(h), alloc=np.zeros((pool.n, h)))
    for x in itertools.product(*[range(c + 1) for c in caps]):
        L = sum(a * w for a, w in zip(x, u))
        out["count"][sum(int(a == c) for a, c in zip(x, caps))] += p[x]; out["loss"][L] += p[x]
        for j in range(pool.n): out["alloc"][j, L] += u[j] * x[j] * p[x]
    return out

def binary_vertex_pool(V, E, p, t=1.0):              # shocks on vertices, regions on edges
    shocks = [([k for k, e in enumerate(E) if v in e], -math.log(1 - p[v]) / t) for v in range(V)]
    return Pool([1] * len(E), [0.0] * len(E), [[1.0]] * len(E), shocks, t)

def binary_edge_pool(V, E, p, t=1.0):                # pairwise shocks on edges, regions on vertices
    return Pool([1] * V, [0.0] * V, [[1.0]] * V, [(e, -math.log(1 - pe) / t) for e, pe in zip(E, p)], t)

def hardcore_Z(V, E, fug):
    Z = 0.0
    for S in itertools.product((0, 1), repeat=V):
        if all(not (S[a] and S[b]) for a, b in E): Z += math.prod(f for f, s in zip(fug, S) if s)
    return Z

def edge_cover_sum(V, E, p):
    return sum(math.prod(pe if o else 1 - pe for pe, o in zip(p, occ)) for occ in itertools.product((0, 1), repeat=len(E))
               if set(u for e, o in zip(E, occ) if o for u in e) >= set(range(V)))

# ---------------------------------------------------------------- all allocations in one forward-backward pass
def _factors_z(pool, ks, H):
    """the 'loss' factors of _factors with the loss axis replaced by the generating function at z = exp(2 pi i k / H),
    k in ks (a trailing batch axis).  Returns dom, factors (vars, array, batched), and for each region the id of its
    final factor and that factor's loss-weighted version, E[u_i X_i z^(u_i X_i) | capped sum]."""
    dom, F, reg = {}, [], {}
    hits = {i: [] for i in range(pool.n)}
    for e, (S, mu) in enumerate(pool.shocks):
        if not S: continue
        ce = max(pool.caps[i] for i in S); lam = pool.t * mu
        if getattr(pool, "binary", False):
            ce = 1; pi = [math.exp(-lam), 1 - math.exp(-lam)]
        else:
            pi = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(ce)]; pi.append(1 - sum(pi))
        dom[("k", e)] = ce + 1; F.append(([("k", e)], np.array(pi), False))
        for i in S: hits[i].append(e)
    for i in range(pool.n):
        c, u = pool.caps[i], pool.unit[i]; v = pool.region_vectors(i); x = np.arange(c + 1)
        zp = np.exp(2j * np.pi * np.outer(u * x, ks) / H)                        # [x, z] = z^(u x)
        g = np.array([v[K] @ zp for K in range(c + 1)]); gw = np.array([(v[K] * u * x) @ zp for K in range(c + 1)])
        E = hits[i]
        if not E: F.append(([], g[0], True)); reg[i] = (len(F) - 1, gw[0]); continue
        prev = ("k", E[0]); pdom = dom[prev]
        if pdom > c + 1:
            a = ("s", i, 0); dom[a] = c + 1; d = np.zeros((pdom, c + 1))
            for k in range(pdom): d[k, min(k, c)] = 1
            F.append(([prev, a], d, False)); prev = a
        for j, e in enumerate(E[1:], start=1):
            a = ("s", i, j); dom[a] = c + 1; ke = ("k", e); d = np.zeros((dom[prev], dom[ke], c + 1))
            for y in range(dom[prev]):
                for k in range(dom[ke]): d[y, k, min(y + k, c)] = 1
            F.append(([prev, ke, a], d, False)); prev = a
        idx = [min(y, c) for y in range(dom[prev])]
        F.append(([prev], g[idx], True)); reg[i] = (len(F) - 1, gw[idx])
    return dom, F, reg

def _contract(ops, out_vars, batched, paths=None):
    """sum-product of factors (vars, array, batched) onto out_vars (+ the batch axis), by numpy einsum.  paths: optional
    dict caching the contraction path by operand labels and shapes (tw_alloc repeats each contraction per chunk)."""
    lab = {}; Z = 0; args = []
    for vs, A, b in ops:
        ids = []
        for v in vs:
            if v not in lab: lab[v] = len(lab) + 1
            ids.append(lab[v])
        args += [A, ids + ([Z] if b else [])]
    out = [lab[v] for v in out_vars] + ([Z] if batched else [])
    if paths is None: return np.einsum(*args, out, optimize=True)
    key = (tuple(tuple(i) for i in args[1::2]), tuple(out), tuple(np.shape(a) for a in args[0::2]))
    if key not in paths: paths[key] = np.einsum_path(*args, out, optimize="greedy")[0]
    return np.einsum(*args, out, optimize=paths[key])

def tw_alloc(pool, order="greedy", chunk=32, plan=None, hook=None):
    """pool-loss pmf p(s) and every region's allocation weights w_i(s) = E[unit_i X_i 1{L = s}], s = 0..h-1, in one
    forward and one backward pass of the same elimination.  The loss axis is replaced by the generating function at
    H >= h roots of unity (convolution becomes a pointwise product), the gradient of G(z) with respect to each region's
    factor gives E[z^L | X_i] contributions (reverse-mode, i.e. junction-tree outside messages), and an inverse real FFT
    returns p and w.  Exact up to floating-point rounding (absolute error ~1e-15).
    plan: optional dict; the elimination order is stored in it and reused by later calls on pools of the same structure
    (hybrid.py varies only the regions' starting levels).  chunk: frequencies per batch; "auto" sizes it so the largest
    table holds about 2^25 complex entries (between 4 and 256).  Contraction paths are cached across batches.
    hook: optional callable hook(s0, ks, F, adj, reg), called after each batch's backward pass with the batch's factors F
    and their adjoints adj[f] = dG/d(factor f) at the batch's frequencies (sensitivity_exact.py uses it for gradients)."""
    t0 = time.perf_counter()
    h = int(sum(c * u for c, u in zip(pool.caps, pool.unit))) + 1; H = 1 << max(1, (h - 1).bit_length())
    kall = np.arange(H // 2 + 1)
    fz = pool.factors_z if hasattr(pool, "factors_z") else (lambda k, HH: _factors_z(pool, k, HH))   # event_model.EventPool
    dom, F0, _ = fz(kall[:1], H)
    if plan is not None and "steps" in plan:
        steps, maxsize = plan["steps"], plan["maxsize"]
    else:
        scopes = {k: set(f[0]) for k, f in enumerate(F0)}; steps = []
        maxsize = (_eliminate_minfill if order == "minfill" else _eliminate)(dom, scopes, lambda v, fids, nxt: steps.append((v, sorted(fids), nxt)))
        if plan is not None: plan.update(steps=steps, maxsize=maxsize)
    consumed = {f for _, fids, _ in steps for f in fids}; paths = {}
    if chunk == "auto": chunk = int(min(256, max(4, 2 ** 25 // maxsize)))
    G = np.zeros(len(kall), complex); W = np.zeros((pool.n, len(kall)), complex)
    for s0 in range(0, len(kall), chunk):
        ks = kall[s0:s0 + chunk]; nz = len(ks)
        _, F, reg = fz(ks, H); facs = dict(enumerate(F))
        for v, fids, nxt in steps:                                                  # forward
            ins = [facs[f] for f in fids]; outv = sorted(set().union(*[set(f[0]) for f in ins]) - {v}, key=str)
            b = any(f[2] for f in ins); facs[nxt] = (outv, _contract(ins, outv, b, paths), b)
        roots = [f for f in facs if f not in consumed]
        vals = {r: (facs[r][1] if facs[r][2] else np.full(nz, complex(facs[r][1]))) for r in roots}
        G[s0:s0 + nz] = np.prod([vals[r] for r in roots], axis=0)
        adj = {}
        for r in roots:                                                             # d G / d root factor
            adj[r] = np.prod([vals[q] for q in roots if q != r], axis=0) if len(roots) > 1 else np.ones(nz, complex)
        for v, fids, nxt in reversed(steps):                                        # backward
            A = adj.pop(nxt); outv = facs.pop(nxt)[0]
            for f in fids:
                others = [facs[g] for g in fids if g != f]
                contrib = _contract([(outv, A, True), ([v], np.ones(dom[v]), False)] + others, facs[f][0], True, paths)
                adj[f] = adj[f] + contrib if f in adj else contrib
        for i, (fid, gw) in reg.items():
            W[i, s0:s0 + nz] = np.einsum("xz,xz->z", adj[fid], gw) if gw.ndim == 2 else adj[fid] * gw
        if hook is not None: hook(s0, ks, F, adj, reg)
    p = np.fft.irfft(np.conj(G), n=H)[:h]; w = np.fft.irfft(np.conj(W), n=H, axis=1)[:, :h]
    return p, w, dict(width=math.log(maxsize) / math.log(2), time=time.perf_counter() - t0, H=H)

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    print("1. variable elimination vs dense exp(tG): random pools, caps in {1, 2, 4}, own events, shocks of 1-4 regions")
    worst = {"all": 0, "count": 0, "loss": 0}
    for trial in range(40):
        n = int(rng.integers(2, 6)); caps = [int(rng.choice([1, 2, 4])) for _ in range(n)]
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.4, n))
        m = int(rng.integers(1, 6))
        shocks = [(sorted(rng.choice(n, size=int(rng.integers(1, min(n, 4) + 1)), replace=False)), rng.uniform(0.02, 0.3)) for _ in range(m)]
        pool = Pool(caps, own, sev, shocks, t=3.0); dt = dense_targets(pool, dense(pool))
        for tg in worst:
            r, _ = tw_solve(pool, tg); ref = dt[tg]
            worst[tg] = max(worst[tg], float(np.max(np.abs(np.atleast_1d(r) - np.atleast_1d(ref)) / np.maximum(np.abs(np.atleast_1d(ref)), 1e-300))))
    print("   max relative difference:", {k: f"{v:.1e}" for k, v in worst.items()})
    print("1b. heterogeneous loss units: loss distribution and per-region allocation weights E[L_j 1{L = s}] vs dense")
    wl = wa = 0
    for trial in range(20):
        n = int(rng.integers(2, 5)); caps = [int(rng.choice([1, 2, 3])) for _ in range(n)]; unit = list(rng.integers(1, 5, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.4, n))
        shocks = [(sorted(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False)), rng.uniform(0.02, 0.3)) for _ in range(int(rng.integers(1, 5)))]
        pool = Pool(caps, own, sev, shocks, t=3.0, unit=unit); dt = dense_targets(pool, dense(pool))
        r, _ = tw_solve(pool, "loss"); wl = max(wl, float(np.max(np.abs(r - dt["loss"]))))
        for j in range(n):
            r, _ = tw_solve(pool, "loss", weight=j); wa = max(wa, float(np.max(np.abs(r - dt["alloc"][j]))))
    print(f"   max absolute difference: loss {wl:.1e}, allocation weights {wa:.1e}")
    print("1c. one-pass tw_alloc (generating function + backward pass) vs dense, same kind of pools")
    wl = wa = 0
    for trial in range(20):
        n = int(rng.integers(2, 5)); caps = [int(rng.choice([1, 2, 3])) for _ in range(n)]; unit = list(rng.integers(1, 5, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.4, n))
        shocks = [(sorted(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False)), rng.uniform(0.02, 0.3)) for _ in range(int(rng.integers(0, 5)))]
        pool = Pool(caps, own, sev, shocks, t=3.0, unit=unit); dt = dense_targets(pool, dense(pool)); pp, ww, _ = tw_alloc(pool)
        wl = max(wl, float(np.max(np.abs(pp - dt["loss"])))); wa = max(wa, float(np.max(np.abs(ww - dt["alloc"]))))
    print(f"   max absolute difference: loss {wl:.1e}, allocation weights {wa:.1e}")
    print("2. binary pools, shocks on vertices: P(all exhausted) = prod p_v * Z_hardcore(G, (1-p)/p)")
    w = 0
    for trial in range(60):
        V = int(rng.integers(3, 9)); E = [e for e in itertools.combinations(range(V), 2) if rng.random() < 0.5]
        if not E: continue
        p = list(rng.uniform(0.02, 0.6, V)); r, _ = tw_solve(binary_vertex_pool(V, E, p), "all")
        ref = math.prod(p) * hardcore_Z(V, E, [(1 - x) / x for x in p]); w = max(w, abs(float(r[0]) - ref) / ref)
    print(f"   max relative difference over 60 random graphs: {w:.1e}")
    print("3. binary pools, pairwise shocks: P(all exhausted) = weighted edge-cover sum")
    w = 0
    for trial in range(60):
        V = int(rng.integers(3, 8)); E = [e for e in itertools.combinations(range(V), 2) if rng.random() < 0.6]
        if not E: continue
        p = list(rng.uniform(0.02, 0.6, len(E))); r, _ = tw_solve(binary_edge_pool(V, E, p), "all")
        ref = edge_cover_sum(V, E, p); w = max(w, abs(float(r[0]) - ref) / max(ref, 1e-300) if ref > 0 else abs(float(r[0])))
    print(f"   max relative difference over 60 random graphs: {w:.1e}")

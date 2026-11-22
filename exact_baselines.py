"""
Paper 1 headline benchmark: exact actuarial methods vs MPS on the same model.

Model: n-country earthquake chain, split pairwise shared events (rate C_PAIR/(n-1) per pair,
own rate L_i - C_PAIR), independent severities, cap c = 4 quarter steps, 3-year term with
cumulative cap.  Target: the full capped joint distribution (hence every target);
we report P(all exhausted) and P(>= half exhausted).

Exact baselines:
  sundt    Sundt (1999) multivariate Panjer recursion for the uncapped compound-Poisson vector,
           |x| f(x) = t * sum_y |y| rho(y) f(x - y), on {0..c-1}^U for every subset U of units
           (2^n marginal recursions), then the capped pmf by a per-unit Moebius map K^{(x)n}.
           Cost ~ (c+1)^n * (#atoms).
  cond     condition on the counts of every common shock (capped at c), units independent given
           the counts (Lindskog-McNeil).  Cost ~ (c+1)^m * n, m = n(n-1)/2 shock types.
  dense    exp(tG) e0 on the (c+1)^n lattice (sparse generator, expm_multiply).
  mps      tn_mps.term_targets (product of commuting gates, compressed at 1e-13).
"""
import numpy as np, itertools, time, math, sys
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from tn_mps import term_targets, L_K, L_T, lam_K, lam_T, C_PAIR, D

C = D - 1          # cap (4 quarter steps)
YEARS = 3

def params(n):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]
    cp = C_PAIR / (n - 1)
    own = Ls - (n - 1) * cp
    assert (own > 0).all()
    return own, ws, cp

# ---------------------------------------------------------------- Sundt / multivariate Panjer
def sundt_marginal(U, own, ws, cp, n, t=YEARS):
    """pmf of the uncapped vector X_U on {0..C-1}^U (C-1 = 3), by |x| f(x) = t sum_y |y| rho(y) f(x-y)."""
    k = len(U)
    if k == 0: return np.ones(())
    pos = {u: a for a, u in enumerate(U)}
    atoms = {}                                              # tuple(y) -> rate
    def add(y, r):
        if max(y) >= C: return                              # leaves the sub-cap grid: irrelevant for f there
        atoms[y] = atoms.get(y, 0.0) + r
    total = 0.0
    for u in U:
        total += own[u]
        for s in range(1, C):
            y = [0] * k; y[pos[u]] = s; add(tuple(y), own[u] * ws[u][s - 1])
    for i, j in itertools.combinations(range(n), 2):
        inI, inJ = i in pos, j in pos
        if not (inI or inJ): continue
        total += cp
        for a in range(1, D):
            for b in range(1, D):
                y = [0] * k
                if inI: y[pos[i]] = a
                if inJ: y[pos[j]] = b
                add(tuple(y), cp * ws[i][a - 1] * ws[j][b - 1])
    shape = (C,) * k
    N = C ** k
    pts = np.array(np.unravel_index(np.arange(N), shape)).T     # N x k
    lev = pts.sum(1)
    strides = np.array([C ** (k - 1 - a) for a in range(k)])
    f = np.zeros(N); f[0] = math.exp(-t * total)
    Y = np.array(list(atoms.keys())); R = np.array(list(atoms.values()))
    Yl = Y.sum(1); Yflat = Y @ strides
    for s in range(1, lev.max() + 1):
        idx = np.nonzero(lev == s)[0]; P = pts[idx]; acc = np.zeros(len(idx))
        for y, r, yl, yf in zip(Y, R, Yl, Yflat):
            if yl > s: continue
            ok = (P >= y).all(1)
            if ok.any(): acc[ok] += yl * r * f[idx[ok] - yf]
        f[idx] = t * acc / s
    return f.reshape(shape)

def sundt_capped(n):
    own, ws, cp = params(n)
    # H on {0..C-1, *}^n : H[x] = P(X_U = x_U), U = coordinates not '*'  (index C means '*')
    H = np.zeros((D,) * n)
    for mask in range(1 << n):
        U = [i for i in range(n) if mask >> i & 1]
        h = sundt_marginal(U, own, ws, cp, n)
        sl = tuple(slice(0, C) if (mask >> i & 1) else C for i in range(n))
        H[sl] = h
    # capped level a < C: P(X = a);  level C: P(X >= C) = P(*) - sum_{a<C} P(a)
    K = np.eye(D); K[C, :C] = -1.0
    g = H
    for ax in range(n): g = np.moveaxis(np.tensordot(K, g, axes=([1], [ax])), 0, ax)
    return g

# ---------------------------------------------------------------- conditioning on shock counts
def cond_all_exhausted(n, t=YEARS):
    own, ws, cp = params(n)
    pairs = list(itertools.combinations(range(n), 2)); m = len(pairs)
    lam = t * cp
    pk = np.array([math.exp(-lam) * lam ** k / math.factorial(k) for k in range(C)]); pk = np.append(pk, 1 - pk.sum())
    # per unit: capped distribution of own events over the term, and the capped k-fold severity powers
    from tn_mps import M_of
    from scipy.linalg import expm
    Ms = [M_of(w) for w in ws]
    v_own = [expm(t * own[i] * (Ms[i] - np.eye(D)))[:, 0] for i in range(n)]
    Mp = [[np.linalg.matrix_power(Ms[i], k) for k in range(D)] for i in range(n)]
    tot = 0.0
    for counts in itertools.product(range(D), repeat=m):
        w = np.prod(pk[list(counts)])
        if w == 0: continue
        pr = w
        for i in range(n):
            v = v_own[i]
            for e, (a, b) in enumerate(pairs):
                if (a == i or b == i) and counts[e]: v = Mp[i][counts[e]] @ v
            pr *= v[C]
            if pr == 0: break
        tot += pr
    return tot

# ---------------------------------------------------------------- dense generator
def dense_capped(n, t=YEARS):
    own, ws, cp = params(n)
    from tn_mps import M_of
    Ms = [sp.csr_matrix(M_of(w)) for w in ws]; I = sp.identity(D, format="csr")
    def kron_list(L):
        out = sp.identity(1, format="csr")
        for X in L: out = sp.kron(out, X, format="csr")
        return out
    S = D ** n; G = sp.csr_matrix((S, S))
    for i in range(n): G = G + own[i] * kron_list([Ms[j] if j == i else I for j in range(n)])
    for i, j in itertools.combinations(range(n), 2):
        G = G + cp * kron_list([Ms[k] if k in (i, j) else I for k in range(n)])
    G = G - sp.identity(S) * (own.sum() + cp * n * (n - 1) / 2)
    e0 = np.zeros(S); e0[0] = 1
    return expm_multiply(t * G, e0).reshape((D,) * n)

def targets_from_dense(g):
    n = g.ndim; ex = np.zeros(n + 1)
    cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
    for k in range(n + 1): ex[k] = g[cnt == k].sum()
    return ex[n], ex[int(np.ceil(n / 2)):].sum()

if __name__ == "__main__":
    which = sys.argv[1:] or ["mps", "sundt", "cond", "dense"]
    print(f"{'method':>6s} {'n':>3s} {'time (s)':>10s} {'P(all exh.)':>14s} {'P(>=half exh.)':>15s} {'note':s}", flush=True)
    if "mps" in which:
        for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 30, 40):
            r = term_targets(n, c=C_PAIR / (n - 1))
            print(f"{'mps':>6s} {n:3d} {r['time']:10.3f} {r['all_exh']:14.6e} {r['ge_half']:15.6e} chi={r['chi_term']}", flush=True)
    if "sundt" in which:
        for n in (2, 3, 4, 5, 6, 7, 8, 9, 10):
            t0 = time.time(); g = sundt_capped(n); dt = time.time() - t0
            a, h = targets_from_dense(g)
            print(f"{'sundt':>6s} {n:3d} {dt:10.3f} {a:14.6e} {h:15.6e} mass={g.sum():.12f} min={g.min():.1e}", flush=True)
    if "cond" in which:
        for n in (2, 3, 4, 5):
            t0 = time.time(); a = cond_all_exhausted(n); dt = time.time() - t0
            print(f"{'cond':>6s} {n:3d} {dt:10.3f} {a:14.6e} {'':>15s} m={n*(n-1)//2} configs={D**(n*(n-1)//2):,}", flush=True)
    if "dense" in which:
        for n in (2, 3, 4, 5, 6, 7, 8):
            t0 = time.time(); g = dense_capped(n); dt = time.time() - t0
            a, h = targets_from_dense(g)
            print(f"{'dense':>6s} {n:3d} {dt:10.3f} {a:14.6e} {h:15.6e} states={D**n:,}", flush=True)

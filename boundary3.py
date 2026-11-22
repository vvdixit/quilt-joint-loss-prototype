"""
Paper 2, Boundary III: state-dependent (non-commuting) dynamics.  Contagion between countries.

Unit i's earthquake events (rate L_i, quarter-step sizes M_i, cap 4) are triggered faster when linked units are
already damaged (level >= 1):
    G = sum_i L_i (M_i - I)_i [ 1 + beta * sum_j c_ij P_j ],      P_j = diag(x_j >= 1).
Terms for i and j do not commute (P_j does not commute with M_j - I), so Paper 1's product formula fails and no
latent variable exists to condition on.  Couplings:
    nn    c_ij = 1 for |i - j| = 1                      (neighbouring countries)
    all   c_ij = 2 / (n - 1) for all j != i             (pool-wide, same maximum multiplier 1 + 2 beta as nn)
    rand  each unit linked to 2 random others, c = 1    (trade / supply-chain network, long-range)

Exact time evolution, no splitting error: uniformisation p(T) = sum_k Pois(k; Lam T) P^k e0, P = I + G / Lam,
with P an MPO built from the terms and compressed, and the MPS compressed after every step (relative cutoff tau).
Reference: sparse dense generator + expm_multiply (n <= 8).  Rank study: exact dense state, cut ranks.
"""
import numpy as np, itertools, time, math, sys
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from tn_mps import MPS, M_of, D, L_K, L_T, lam_K, lam_T
from latent_poly import _compress
T = 3.0
C = D - 1
Pd = np.diag((np.arange(D) >= 1).astype(float))

def couplings(n, kind, seed=1):
    c = np.zeros((n, n))
    if kind == "nn":
        for i in range(n - 1): c[i, i + 1] = c[i + 1, i] = 1.0
    elif kind == "all":
        c[:] = 2.0 / (n - 1); np.fill_diagonal(c, 0.0)
    elif kind == "rand":
        rng = np.random.default_rng(seed)
        for i in range(n):
            for j in rng.choice([k for k in range(n) if k != i], 2, replace=False): c[i, j] = 1.0
    return c

def rcm_order(c):
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    return list(reverse_cuthill_mckee(sp.csr_matrix(((c + c.T) > 0).astype(float)), symmetric_mode=True))

def model(n, beta, kind):
    Ls = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    Ms = [M_of(lam_K / L_K if i % 2 == 0 else lam_T / L_T) for i in range(n)]
    if kind.startswith("randrcm"):                         # same network and units, relabelled in RCM order
        seed = int(kind.split(":")[1]) if ":" in kind else 1
        c0 = couplings(n, "rand", seed); perm = rcm_order(c0)
        c = c0[np.ix_(perm, perm)]; Ls = Ls[perm]; Ms = [Ms[k] for k in perm]
    else:
        c = couplings(n, kind)
    Lam = float((Ls * (1 + beta * c.sum(1))).sum())
    return Ls, Ms, c, Lam

# ------------------------------------------------------------------ dense reference
def dense_generator(n, beta, kind):
    Ls, Ms, c, Lam = model(n, beta, kind); I = sp.identity(D, format="csr")
    def kron_list(L):
        out = sp.identity(1, format="csr")
        for X in L: out = sp.kron(out, X, format="csr")
        return out
    A = [sp.csr_matrix(Ls[i] * (Ms[i] - np.eye(D))) for i in range(n)]
    G = sp.csr_matrix((D ** n, D ** n))
    for i in range(n):
        G = G + kron_list([A[i] if k == i else I for k in range(n)])
        for j in range(n):
            if c[i, j]:
                G = G + beta * c[i, j] * kron_list([A[i] if k == i else (sp.csr_matrix(Pd) if k == j else I) for k in range(n)])
    return G

def dense_state(n, beta, kind):
    e0 = np.zeros(D ** n); e0[0] = 1
    return expm_multiply(T * dense_generator(n, beta, kind), e0).reshape((D,) * n)

def cut_rank(p, tau=1e-13):
    n = p.ndim; r = []
    for j in range(1, n):
        sv = np.linalg.svd(p.reshape(D ** j, -1), compute_uv=False); r.append(int((sv > tau * sv[0]).sum()))
    return max(r)

# ------------------------------------------------------------------ MPO for P = I + G / Lam
def mpo_P(n, beta, kind, tol=1e-14):
    Ls, Ms, c, Lam = model(n, beta, kind)
    one = {i: Ls[i] * (Ms[i] - np.eye(D)) / Lam for i in range(n)}
    two = []                                               # (a, b, op_a, op_b), a < b
    for i in range(n):
        for j in range(n):
            if c[i, j]:
                Ai = beta * c[i, j] * Ls[i] * (Ms[i] - np.eye(D)) / Lam
                two.append((min(i, j), max(i, j), Ai if i < j else Pd, Pd if i < j else Ai))
    I = np.eye(D); W = []
    for s in range(n):
        left = [t for t in two if t[0] < s <= t[1]]       # channels open on the left cut of site s
        right = [t for t in two if t[0] <= s < t[1]]
        lidx = {id(t): 2 + k for k, t in enumerate(left)}; ridx = {id(t): 2 + k for k, t in enumerate(right)}
        Wl = np.zeros((2 + len(left), D, D, 2 + len(right)))
        Wl[0, :, :, 0] = I; Wl[1, :, :, 1] = I; Wl[0, :, :, 1] = one[s]   # start->start, fin->fin, start->fin
        for t in two:
            a, b, oa, ob = t
            if a == s: Wl[0, :, :, ridx[id(t)]] += oa
            elif b == s: Wl[lidx[id(t)], :, :, 1] += ob
            elif a < s < b: Wl[lidx[id(t)], :, :, ridx[id(t)]] += I
        W.append(Wl)
    W[0] = W[0][:1]                                        # left boundary: start
    W[-1] = (W[-1][..., 0] + W[-1][..., 1])[..., None]     # right boundary: identity path + finished
    mpo = MPS(n); mpo.A = [w.reshape(w.shape[0], D * D, w.shape[3]) for w in W]
    _compress(mpo, tol)
    return [a.reshape(a.shape[0], D, D, a.shape[2]) for a in mpo.A], Lam

def apply_mpo(W, psi):
    out = MPS(psi.n)
    out.A = [np.einsum("loir,aib->laorb", w, a).reshape(w.shape[0] * a.shape[0], D, w.shape[3] * a.shape[2])
             for w, a in zip(W, psi.A)]
    return out

def mps_add(x, y, wx, wy):
    n = x.n; out = MPS(n)
    for s in range(n):
        A, B = x.A[s], y.A[s]
        if s == 0:      out.A[s] = np.concatenate([wx * A, wy * B], axis=2)
        elif s == n - 1: out.A[s] = np.concatenate([A, B], axis=0)
        else:
            C_ = np.zeros((A.shape[0] + B.shape[0], D, A.shape[2] + B.shape[2]))
            C_[:A.shape[0], :, :A.shape[2]] = A; C_[A.shape[0]:, :, A.shape[2]:] = B; out.A[s] = C_
    return out

def evolve(n, beta, kind, tau=1e-13):
    t0 = time.time()
    W, Lam = mpo_P(n, beta, kind); lt = Lam * T
    K = int(lt + 12 * math.sqrt(lt) + 30)
    logp = -lt; v = MPS(n); acc = MPS(n); acc.A[0] = acc.A[0] * math.exp(logp); chi_max = 1
    for k in range(1, K + 1):
        v = apply_mpo(W, v); _compress(v, tau); chi_max = max(chi_max, v.max_bond)
        logp += math.log(lt / k)
        acc = mps_add(acc, v, 1.0, math.exp(logp)); _compress(acc, tau)
    return acc, dict(chi=acc.max_bond, chi_steps=chi_max, mpo_bond=max(w.shape[3] for w in W),
                     K=K, time=time.time() - t0)

def exhausted_count(psi):
    v = np.zeros((1, 1)); v[0, 0] = 1
    for A in psi.A:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + 1))
        new[:, :S] += np.einsum("ls,lxr->rs", v, A[:, :C, :]); new[:, 1:] += np.einsum("ls,lr->rs", v, A[:, C, :])
        v = new
    return v[0]

def dense_count(p):
    n = p.ndim; cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
    return np.array([p[cnt == k].sum() for k in range(n + 1)])

def evolve_steps(n, beta, kind, tau=1e-13, lam_step=1e9, tail=1e-16, cap=None):
    """exp(T G) e0 in S steps; each step exp(dt G) = e^{-l} sum_k l^k/k! P^k (l = Lam dt) in Horner form,
    q <- p + (l/k) P q for k = K..1, so every intermediate is a positive mixture close to the stepped state."""
    t0 = time.time()
    W, Lam = mpo_P(n, beta, kind)
    S = max(1, int(math.ceil(Lam * T / lam_step))); l = Lam * T / S
    from scipy.stats import poisson
    K = int(poisson.isf(tail, l)) + 2                     # Poisson(l) tail beyond K below `tail`
    p = MPS(n); chi_max = 1
    for _ in range(S):
        q = p
        for k in range(K, 0, -1):
            q = mps_add(p, apply_mpo(W, q), 1.0, l / k); _compress(q, tau); chi_max = max(chi_max, q.max_bond)
            if cap and chi_max > cap:
                return None, dict(chi=None, chi_steps=chi_max, mpo_bond=max(w.shape[3] for w in W), K=K, time=time.time() - t0)
        q.A[0] = q.A[0] * math.exp(-l); p = q
    return p, dict(chi=p.max_bond, chi_steps=chi_max, mpo_bond=max(w.shape[3] for w in W), K=K * S, time=time.time() - t0)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    betas = (0.0, 1.0, 3.0, 10.0, 30.0)
    if part in ("validate", "all"):
        print("validation: MPS uniformisation vs dense expm_multiply, max |diff| over exhausted-count distribution", flush=True)
        for kind in ("nn", "all", "rand"):
            for beta in (3.0, 30.0):
                n = 6; d = dense_count(dense_state(n, beta, kind)); psi, info = evolve_steps(n, beta, kind)
                e = exhausted_count(psi)
                print(f"  {kind:4s} beta={beta:4.0f} n={n}: max|diff|={np.abs(e - d).max():.1e}  P(all) dense {d[n]:.6e} "
                      f"mps {e[n]:.6e}  chi={info['chi']}", flush=True)
    if part in ("rank", "all"):
        n = 8
        print(f"\nexact dense state, n={n}: max cut rank (tau=1e-13) and P(>=3 exhausted)", flush=True)
        print(f"{'beta':>5s} " + " ".join(f"{k+' rank':>9s} {k+' P(>=3)':>11s}" for k in ("nn", "all", "rand")), flush=True)
        for beta in betas:
            row = []
            for kind in ("nn", "all", "rand"):
                p = dense_state(n, beta, kind); row.append(f"{cut_rank(p):9d} {dense_count(p)[3:].sum():11.3e}")
            print(f"{beta:5.0f} " + " ".join(row), flush=True)
    if part == "seeds":
        cap = 800
        print(f"random networks, seeds 2-4, RCM order, beta = 1; cap {cap}", flush=True)
        for n in (8, 10, 12, 14):
            for seed in (2, 3, 4):
                c0 = couplings(n, "rand", seed); perm = rcm_order(c0); cc = c0[np.ix_(perm, perm)] + c0[np.ix_(perm, perm)].T
                cross = max(int((cc[:j, j:] > 0).sum()) for j in range(1, n))
                psi, info = evolve_steps(n, 1.0, f"randrcm:{seed}", cap=cap)
                chi = info['chi'] if psi is not None else '>cap'
                print(f"  n={n:3d} seed={seed} max links across a cut={cross:3d} chi={chi} chi_steps={info['chi_steps']} "
                      f"time={info['time']:.1f}s", flush=True)
    if part == "scale3":
        cap = 800
        print(f"random network in reverse Cuthill-McKee order; abort when an intermediate bond exceeds {cap}", flush=True)
        print(f"{'kind':>7s} {'beta':>5s} {'n':>4s} {'chi':>5s} {'chi_steps':>9s} {'mpo':>4s} {'K':>4s} {'time':>8s} "
              f"{'P(>=3 exh.)':>12s} {'P(>=n/2)':>10s} {'P(all)':>10s}", flush=True)
        for beta in (1.0, 10.0):
            for n in (6, 8, 10, 12, 14, 16, 18):
                psi, info = evolve_steps(n, beta, "randrcm", cap=cap)
                if psi is None:
                    print(f"randrcm {beta:5.0f} {n:4d} {'>cap':>5s} {info['chi_steps']:9d} {info['mpo_bond']:4d} {info['K']:4d} "
                          f"{info['time']:7.1f}s  aborted", flush=True); break
                cnt = exhausted_count(psi)
                print(f"randrcm {beta:5.0f} {n:4d} {info['chi']:5d} {info['chi_steps']:9d} {info['mpo_bond']:4d} {info['K']:4d} "
                      f"{info['time']:7.1f}s {cnt[3:].sum():12.4e} {cnt[n//2:].sum():10.3e} {cnt[n]:10.3e}", flush=True)
    if part == "scale2":
        cap = 800
        print(f"MPS (tau=1e-13), Horner single step; abort when an intermediate bond exceeds {cap}", flush=True)
        print(f"{'kind':>4s} {'beta':>5s} {'n':>4s} {'chi':>5s} {'chi_steps':>9s} {'mpo':>4s} {'K':>4s} {'time':>8s} "
              f"{'P(>=3 exh.)':>12s} {'E[#exh.]':>9s}", flush=True)
        for kind, ns in (("nn", (8, 16, 30, 50)), ("all", (8, 12, 16, 24, 30)), ("rand", (6, 8, 10, 12, 14))):
            for beta in (1.0, 10.0):
                for n in ns:
                    psi, info = evolve_steps(n, beta, kind, cap=cap)
                    if psi is None:
                        print(f"{kind:>4s} {beta:5.0f} {n:4d} {'>cap':>5s} {info['chi_steps']:9d} {info['mpo_bond']:4d} {info['K']:4d} "
                              f"{info['time']:7.1f}s  aborted", flush=True); break
                    cnt = exhausted_count(psi)
                    print(f"{kind:>4s} {beta:5.0f} {n:4d} {info['chi']:5d} {info['chi_steps']:9d} {info['mpo_bond']:4d} "
                          f"{info['K']:4d} {info['time']:7.1f}s {cnt[3:].sum():12.4e} {(np.arange(n+1)*cnt).sum():9.4f}", flush=True)
    if part in ("scale", "all"):
        print(f"\nMPS (tau=1e-13): bond dimension of the term state, max over steps, MPO bond, time", flush=True)
        print(f"{'kind':>4s} {'beta':>5s} {'n':>4s} {'chi':>5s} {'chi_steps':>9s} {'mpo':>4s} {'K':>4s} {'time':>8s} "
              f"{'P(>=3 exh.)':>12s} {'E[#exh.]':>9s}", flush=True)
        for kind, ns in (("nn", (8, 16, 30, 50)), ("all", (8, 16, 30)), ("rand", (8, 12, 16, 20))):
            for beta in (1.0, 3.0, 10.0):
                for n in ns:
                    psi, info = evolve_steps(n, beta, kind); cnt = exhausted_count(psi)
                    print(f"{kind:>4s} {beta:5.0f} {n:4d} {info['chi']:5d} {info['chi_steps']:9d} {info['mpo_bond']:4d} "
                          f"{info['K']:4d} {info['time']:7.1f}s {cnt[3:].sum():12.4e} {(np.arange(n+1)*cnt).sum():9.4f}", flush=True)

"""
Tensor-network (MPS) contraction of the n-country ADB earthquake chain.

Key structural fact: every term of the generator is a capped-shift operator on one or two
sites, and capped shifts on a site commute (min(min(a+k,4)+j,4) = min(a+k+j,4)).  Hence
    exp(G) = prod_i exp(G_i) * prod_{i<j} exp(G_ij)      exactly, in any order.
The annual distribution is therefore an MPS obtained by applying local 5x5 gates and
pairwise 25x25 gates to the product state |0...0>, compressing after each gate.  The
three-year capped aggregation is a site-wise capped convolution of MPS, and the targets
are contractions with product observables or a running-sum transfer matrix.
No 5^n vector is ever formed.  Everything is numpy.
"""
import numpy as np, time, itertools
from scipy.linalg import expm
from adb_model import compound_poisson_rates, TAILS, COND

D = 5                                   # quarter steps 0..4 per country (earthquake sub-limit)
L_K, lam_K = compound_poisson_rates(TAILS["KGZ"]); L_T, lam_T = compound_poisson_rates(TAILS["TJK"])
C_PAIR = 0.5 * (COND["TJK|KGZ"] * L_K + COND["KGZ|TJK"] * L_T)

def shift(k):                            # T_k[min(a+k,4), a] = 1
    T = np.zeros((D, D))
    for a in range(D): T[min(a + k, D - 1), a] = 1
    return T

def M_of(w):                             # size-mixture shift operator sum_k w_k T_k
    return sum(w[k - 1] * shift(k) for k in range(1, 5))

# ------------------------------------------------------------------ minimal MPS
class MPS:
    def __init__(self, n):
        self.A = [np.zeros((1, D, 1)) for _ in range(n)]
        for a in self.A: a[0, 0, 0] = 1.0
        self.n = n
    @property
    def max_bond(self): return max(a.shape[2] for a in self.A)

    def apply_local(self, s, M):
        self.A[s] = np.einsum("xy,lyr->lxr", M, self.A[s])

    def apply_pair(self, i, j, P):
        """P: 25x25 operator on sites (i,j), index [(oi,oj),(ii,ij)]; i<j, any distance."""
        P4 = P.reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D * D, D * D)   # [(oi,ii),(oj,ij)]
        U, s, Vt = np.linalg.svd(P4, full_matrices=False)
        keep = s > 1e-14; U, s, Vt = U[:, keep], s[keep], Vt[keep]; r = len(s)
        Wi = (U * np.sqrt(s)).reshape(D, D, r)                                    # [oi, ii, r]
        Wj = (np.sqrt(s)[:, None] * Vt).reshape(r, D, D)                          # [r, oj, ij]
        # site i: new bond = old bond x r
        A = self.A[i]; self.A[i] = np.einsum("oir,lis->lors", Wi, A).reshape(A.shape[0], D, A.shape[2] * r)
        for m in range(i + 1, j):                                                 # identity MPO, bond r carried
            A = self.A[m]; l, _, rr = A.shape
            B = np.einsum("lxr,pq->plxqr", A, np.eye(r)).reshape(r * l, D, r * rr)
            self.A[m] = B
        A = self.A[j]; self.A[j] = np.einsum("roi,lis->rlos", Wj, A).reshape(A.shape[0] * r, D, A.shape[2])

    def compress(self, tol=1e-13):
        # left-canonical sweep (QR)
        for s in range(self.n - 1):
            l, d, r = self.A[s].shape
            Q, R = np.linalg.qr(self.A[s].reshape(l * d, r))
            self.A[s] = Q.reshape(l, d, -1)
            self.A[s + 1] = np.einsum("ab,bxr->axr", R, self.A[s + 1])
        # right sweep with SVD truncation
        for s in range(self.n - 1, 0, -1):
            l, d, r = self.A[s].shape
            U, sv, Vt = np.linalg.svd(self.A[s].reshape(l, d * r), full_matrices=False)
            keep = sv > tol * sv[0] if sv[0] > 0 else sv > 0
            keep[0] = True
            U, sv, Vt = U[:, keep], sv[keep], Vt[keep]
            self.A[s] = Vt.reshape(-1, d, r)
            self.A[s - 1] = np.einsum("lxa,ab->lxb", self.A[s - 1], U * sv)

    def contract_product(self, vecs):
        v = np.ones(1)
        for s in range(self.n):
            v = np.einsum("l,lxr,x->r", v, self.A[s], vecs[s])
        return float(v[0])

    def sum_distribution(self):
        """Distribution of S = sum of site values (0..4n) by transfer-matrix contraction."""
        v = np.zeros((1, 1)); v[0, 0] = 1.0                         # [bond, sum]
        for s in range(self.n):
            A = self.A[s]; l, d, r = A.shape; S = v.shape[1]
            new = np.zeros((r, S + D - 1))
            for x in range(d):
                new[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
            v = new
        return v[0]

def capped_convolve(X, Y, tol=1e-13):
    """Z = min(X + Y, 4) site-wise, X and Y independent MPS -> MPS."""
    K = np.zeros((D, D, D))
    for x in range(D):
        for y in range(D): K[x, y, min(x + y, D - 1)] = 1
    Z = MPS(X.n)
    for s in range(X.n):
        A, B = X.A[s], Y.A[s]
        C = np.einsum("lxr,mys,xyz->lmzrs", A, B, K)
        Z.A[s] = C.reshape(A.shape[0] * B.shape[0], D, A.shape[2] * B.shape[2])
    Z.compress(tol)
    return Z

# ------------------------------------------------------------------ model builders
def annual_mps(n, c=C_PAIR, tol=1e-13):
    Ls = [L_K if i % 2 == 0 else L_T for i in range(n)]
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]
    Ms = [M_of(w) for w in ws]
    psi = MPS(n)
    for i in range(n):                                               # country-only events
        own = Ls[i] - (n - 1) * c
        psi.apply_local(i, expm(own * (Ms[i] - np.eye(D))))
    for i, j in itertools.combinations(range(n), 2):                 # pairwise shared events
        P = expm(c * (np.kron(Ms[i], Ms[j]) - np.eye(D * D)))
        psi.apply_pair(i, j, P); psi.compress(tol)
    return psi

def term_targets(n, years=3, c=C_PAIR, tol=1e-13):
    t0 = time.time()
    p1 = annual_mps(n, c, tol); chi_annual = p1.max_bond
    term = p1
    for _ in range(years - 1): term = capped_convolve(term, p1, tol)
    chi_term = term.max_bond
    all_exh = term.contract_product([np.array([0, 0, 0, 0, 1.0])] * n)
    half = int(np.ceil(n / 2))
    # P(>= half exhausted): inclusion via sum of indicator of exhaustion per site -> running sum of 1[a=4]
    # reuse sum_distribution on a transformed MPS: map site value to 0/1
    ind = MPS(n); ind.A = [np.einsum("lxr,xy->lyr", A, np.array([[1,0],[1,0],[1,0],[1,0],[0,1.]])) for A in term.A]
    v = np.zeros((1, 1)); v[0, 0] = 1
    for s in range(n):
        A = ind.A[s]; l, d, r = A.shape; S = v.shape[1]; new = np.zeros((r, S + 1))
        for x in range(2): new[:, x:x + S] += np.einsum("ls,lr->rs", v, A[:, x, :])
        v = new
    ge_half = v[0, half:].sum()
    sdist = term.sum_distribution()                                   # S = total quarter steps, L = 70m*S/4
    return dict(n=n, chi_annual=chi_annual, chi_term=chi_term, all_exh=all_exh, ge_half=ge_half,
                sum_dist=sdist, time=time.time() - t0)

if __name__ == "__main__":
    import scaling_n  # noqa: F401  (reuse exact reference for n<=5 below via its functions)
    from scaling_n import annual as exact_annual, term as exact_term
    print(f"{'n':>2s} {'chi_ann':>7s} {'chi_term':>8s} {'time':>8s} {'P(all exhausted)':>17s} {'exact (n<=5)':>13s} {'rel.diff':>9s} {'P(>=half exh.)':>15s} {'P(L > n*40m)':>13s}")
    for n in [2, 3, 4, 5, 6, 8, 10, 12]:
        r = term_targets(n)
        ref = ""
        rd = ""
        if n <= 5:
            p, states = exact_annual(n); tt = exact_term(p, states); ex = tt[(states == 4).sum(1) == n].sum()
            ref = f"{ex:13.4e}"; rd = f"{abs(r['all_exh'] - ex) / ex:9.1e}"
        S = r["sum_dist"]; L_over = S[np.arange(len(S)) * 70 / 4 > n * 40].sum()
        print(f"{n:2d} {r['chi_annual']:7d} {r['chi_term']:8d} {r['time']:7.2f}s {r['all_exh']:17.4e} {ref:>13s} {rd:>9s} {r['ge_half']:15.4e} {L_over:13.4e}")

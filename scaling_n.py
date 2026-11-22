"""Extend the ADB earthquake CTMC to n countries (pairwise shared events at the base rate c)
and track how the rare joint tail, and the classical/quantum query counts, scale with n."""
import numpy as np, itertools, time
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import expm_multiply
from adb_model import compound_poisson_rates, TAILS, COND

L_K, lam_K = compound_poisson_rates(TAILS["KGZ"]); L_T, lam_T = compound_poisson_rates(TAILS["TJK"])
c = 0.5 * (COND["TJK|KGZ"] * L_K + COND["KGZ|TJK"] * L_T)     # base-case shared rate per pair

def annual(n):
    Ls = [L_K if i % 2 == 0 else L_T for i in range(n)]
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]
    S = 5 ** n
    G = lil_matrix((S, S))
    states = list(itertools.product(range(5), repeat=n))
    idx = {s: i for i, s in enumerate(states)}
    for s in states:
        i = idx[s]
        for u in range(n):                                   # single-country events
            own = Ls[u] - (n - 1) * c
            for k in range(1, 5):
                t = list(s); t[u] = min(s[u] + k, 4); G[i, idx[tuple(t)]] += own * ws[u][k - 1]
        for u, v in itertools.combinations(range(n), 2):   # pairwise shared events
            for k in range(1, 5):
                for j in range(1, 5):
                    t = list(s); t[u] = min(s[u] + k, 4); t[v] = min(s[v] + j, 4)
                    G[i, idx[tuple(t)]] += c * ws[u][k - 1] * ws[v][j - 1]
    G = csr_matrix(G); G = G - csr_matrix((np.asarray(G.sum(1)).ravel(), (range(S), range(S))), shape=(S, S))
    e0 = np.zeros(S); e0[0] = 1
    return expm_multiply(G.T.tocsr(), e0), np.array(states)

def term(p, states, years=3):
    n = states.shape[1]; S = len(p)
    t = np.zeros(S); t[0] = 1
    key = (5 ** np.arange(n)[::-1])
    for _ in range(years):
        new = np.zeros(S)
        nz = np.nonzero(t)[0]
        for i in nz:
            summed = np.minimum(states[i] + states, 4) @ key
            np.add.at(new, summed, t[i] * p)
        t = new
    return t

if __name__ == "__main__":
    pass
print(f"{"n":>2s} {'states':>8s} {'exact time':>11s} {'P(all exhausted)':>17s} {'P(>=half exhausted)':>20s} {'MC paths @10%':>14s} {'QAE queries @10%':>17s} {'ratio':>7s}")
for n in range(2, 6):
    t0 = time.time(); p, states = annual(n); tt = term(p, states); dt = time.time() - t0
    ex = (states == 4).sum(1)
    a_all = tt[ex == n].sum(); a_half = tt[ex >= np.ceil(n / 2)].sum()
    mc = 1 / (0.1 ** 2 * a_all); qae = 150 / (0.1 * np.sqrt(a_all))
    print(f"{n:2d} {5**n:8,d} {dt:10.2f}s {a_all:17.3e} {a_half:20.3e} {mc:14.2e} {qae:17.2e} {mc/qae:7.0f}")

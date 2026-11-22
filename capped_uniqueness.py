"""
Capped pairwise shocks: is there a uniqueness transition on the regular tree?

Model (unit severities).  Regions on the vertices of a graph, pairwise shocks on its edges.  Shock e occurs k_e times
over the term, k_e ~ Poisson(lam) capped at c (only the capped count matters); region v has own events N_v ~ Poisson(nu).
v is exhausted when N_v + sum_e k_e >= c.  Given 'all exhausted', the shock counts follow
    mu(k) prop. to prod_e pi(k_e) prod_v F(min(S_v, c)),   F(s) = P(N >= c - s) (F(c) = 1),
an antiferromagnetic model on the edge variables (log F is concave, so the vertex factor is submodular).

Tree recursion on the (Delta - 1)-ary tree below an edge: R_v(k) = sum_s g(s) F(min(k + s, c)), g = law of the capped
sum of the Delta - 1 child edges, each weighted by pi(j) R_child(j).  Boundary at depth L: the child edges of the
deepest vertices pinned to 0 or to c.  Uniqueness on the tree <=> the top edge's marginal forgets the boundary as L grows.
Reported: TV distance between the top-edge marginals under the two pinnings, at depth L = 400 (and 200, to see decay).
c = 1 is the edge-cover model, where correlation decay is known (Lin-Liu-Lu 2014; Liu-Lu-Zhang 2014): a sanity check.
"""
import math, sys
import numpy as np

def pois_capped(lam, c):
    p = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(c)]; p.append(max(0.0, 1 - sum(p))); return np.array(p)

def F_of(nu, c):
    """F(s) = P(N >= c - s) for s = 0..c, N ~ Poisson(nu)."""
    out = []
    for s in range(c + 1):
        j = c - s
        out.append(1.0 if j <= 0 else 1 - sum(math.exp(-nu) * nu ** i / math.factorial(i) for i in range(j)) if nu > 0 else (1.0 if j <= 0 else 0.0))
    return np.array(out)

def step(R, pi, F, d, c):
    w = pi * R; w = w / w.sum()                     # one child edge's law (up to normalisation)
    g = np.zeros(c + 1); g[0] = 1.0
    for _ in range(d):                               # capped convolution of d children
        h = np.zeros(c + 1)
        for a in range(c + 1):
            for b in range(c + 1): h[min(a + b, c)] += g[a] * w[b]
        g = h
    Rn = np.array([sum(g[s] * F[min(k + s, c)] for s in range(c + 1)) for k in range(c + 1)])
    return Rn / Rn.sum()

def top_marginal(R, pi):
    m = pi * R * R; return m / m.sum()

def uniqueness_gap(Delta, c, lam, nu, L=400):
    pi, F, d = pois_capped(lam, c), F_of(nu, c), Delta - 1
    out = {}
    for pin in (0, c):
        R = np.zeros(c + 1); R[pin] = 1.0            # boundary edge pinned to 0 or to c
        hist = []
        for depth in range(1, L + 1):
            R = step(R, pi, F, d, c)
            if depth in (L // 2, L // 2 + 1, L - 1, L): hist.append(top_marginal(R, pi))
        out[pin] = hist
    tv = lambda a, b: 0.5 * np.abs(a - b).sum()
    # antiferromagnetic: compare both parities; report the largest distance at the deepest pair, and at half depth
    deep = max(tv(out[0][2], out[c][2]), tv(out[0][3], out[c][3]))
    half = max(tv(out[0][0], out[c][0]), tv(out[0][1], out[c][1]))
    return deep, half

if __name__ == "__main__":
    lams = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
    for nu_label, q_target in (("no own events", 0.0), ("own exhaustion prob 1%", 0.01), ("own exhaustion prob 10%", 0.10)):
        print(f"\n=== {nu_label} ===")
        print(f"{'Delta':>5s} {'c':>2s} | " + " ".join(f"lam={l:<7g}" for l in lams) + "   (TV gap at depth 400 / at 200)")
        for Delta in (3, 4, 6):
            for c in (1, 2, 3, 4):
                if q_target == 0.0: nu = 0.0
                else:                                   # choose nu so that P(N >= c) = q_target
                    lo, hi = 0.0, 50.0
                    for _ in range(200):
                        mid = 0.5 * (lo + hi); q = 1 - sum(math.exp(-mid) * mid ** i / math.factorial(i) for i in range(c))
                        lo, hi = (mid, hi) if q < q_target else (lo, mid)
                    nu = 0.5 * (lo + hi)
                cells = []
                for lam in lams:
                    deep, half = uniqueness_gap(Delta, c, lam, nu)
                    cells.append(f"{deep:.1e}/{half:.0e}")
                print(f"{Delta:5d} {c:2d} | " + " ".join(f"{x:>13s}" for x in cells), flush=True)

def corr_length(Delta, c, lam, nu=0.0, Lmax=4000, floor=1e-12):
    """correlation length xi (tree levels): gap(L) ~ exp(-L/xi), fitted where floor < gap < 1e-2; inf if no decay."""
    pi, F, d = pois_capped(lam, c), F_of(nu, c), Delta - 1
    Rp = np.zeros(c + 1); Rp[c] = 1.0; Rm = np.zeros(c + 1); Rm[0] = 1.0
    tv = lambda a, b: 0.5 * np.abs(a - b).sum(); Ls, gs = [], []
    for L in range(1, Lmax + 1):
        Rp, Rm = step(Rp, pi, F, d, c), step(Rm, pi, F, d, c)
        g = tv(top_marginal(Rp, pi), top_marginal(Rm, pi))
        if floor < g < 1e-2: Ls.append(L); gs.append(g)
        if g < floor: break
    if len(Ls) < 4: return (0.0 if g < floor else float("inf")), g
    slope = np.polyfit(Ls, np.log(gs), 1)[0]
    return (-1 / slope if slope < 0 else float("inf")), g

def hardcore_corr_length(Delta, p, Lmax=4000, floor=1e-12):
    """same for the shock-on-vertex model of Theorem 5 (hard-core, activity (1-p)/p): ratio recursion R = lam/(1+R)^d."""
    lam, d = (1 - p) / p, Delta - 1
    Rp, Rm = 1e12, 0.0; Ls, gs = [], []
    occ = lambda R: R / (1 + R)
    for L in range(1, Lmax + 1):
        Rp, Rm = lam / (1 + Rp) ** d, lam / (1 + Rm) ** d
        g = abs(occ(Rp) - occ(Rm))
        if floor < g < 1e-2: Ls.append(L); gs.append(g)
        if g < floor: break
    if len(Ls) < 4: return (0.0 if g < floor else float("inf")), g
    slope = np.polyfit(Ls, np.log(gs), 1)[0]
    return (-1 / slope if slope < 0 else float("inf")), g

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "xi":
    Delta = 4
    print(f"correlation length (tree levels) on the {Delta}-regular tree, no own events")
    probs = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5]
    print("pairwise shocks, caps c (lam = shock's Poisson mean over the term; term probability p = 1 - exp(-lam))")
    for c in (1, 2, 3, 4):
        row = []
        for p in probs:
            xi, g = corr_length(Delta, c, -math.log(1 - p)); row.append(f"{xi:8.2f}" if xi < float('inf') else "     inf")
        print(f"  c={c}: " + " ".join(f"p={p}:{r}" for p, r in zip(probs, row)), flush=True)
    print("shocks on vertices, each hitting Delta regions (Theorem 5, hard-core; threshold p = 0.372 for Delta = 4)")
    row = []
    for p in probs:
        xi, g = hardcore_corr_length(Delta, p); row.append(f"{xi:8.2f}" if xi < float('inf') else "     inf")
    print("        " + " ".join(f"p={p}:{r}" for p, r in zip(probs, row)), flush=True)

"""
Log-concavity of F(s) = P(region exhausted | s of its pair-shock events occurred) (Lemma 2 and its discussion).
Own events ~ compound Poisson (rate nu over the term, severity law w on 1..c steps); each pair-shock event moves the
region by an independent draw from the same w; cap c.  F is log-concave iff F(s)^2 >= F(s-1) F(s+1) for s = 1..c-1
(F = 1 from s = c on).
 1. the ADB severity laws (Kyrgyz, Tajik), cap 4, three-year term, a share of the own rate moved to pair shocks
    -> capped_logconcave.txt
 2. random severity laws (Dirichlet(1,...,1) on 1..c steps, own rate drawn from a fixed list), 4,000 per cap, plus a
    constructed counterexample and some fixed laws -> severity_logconcave.txt
"""
import sys
import numpy as np
from tn_mps import L_K, lam_K, L_T, lam_T

def own_law(nu, w, c):
    """capped law on 0..c of a compound Poisson(nu) total with step law w (w[k-1] = P(k steps))."""
    p = np.zeros(c + 1); p[0] = 1.0; out = np.zeros(c + 1); term = p.copy(); k = 0; pk = np.exp(-nu)
    while True:
        out += pk * term
        k += 1; pk *= nu / k
        if pk < 1e-18 and k > 3 * nu + 10: break
        new = np.zeros(c + 1)
        for a in range(c + 1):
            for s in range(1, len(w) + 1): new[min(a + s, c)] += term[a] * w[s - 1]
        term = new
    out[c] += max(0.0, 1 - out.sum()); return out

def F_of(nu, w, c, smax=None):
    smax = c + 2 if smax is None else smax
    law = own_law(nu, w, c); F = []
    for s in range(smax + 1):
        F.append(law[c]); new = np.zeros(c + 1)
        for a in range(c + 1):
            for k in range(1, len(w) + 1): new[min(a + k, c)] += law[a] * w[k - 1]
        law = new
    return np.array(F)

def logconcave(F, tol=1e-12):
    return all(F[s] ** 2 >= F[s - 1] * F[s + 1] - tol for s in range(1, len(F) - 1))

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("adb", "both"):
        lines = []
        for name, L, lam in (("Kyrgyz", L_K, lam_K), ("Tajik ", L_T, lam_T)):
            w = np.asarray(lam) / L
            for share in (0.0, 0.1, 0.3, 0.6):
                F = F_of((1 - share) * L * 3.0, w, 4, smax=12)
                lines.append(f"{name} share {share}: F(0..5) = " + " ".join(f"{x:.4f}" for x in F[:6])
                             + f"  log-concave on s = 0..12: {logconcave(F)}  (F(0) = P(own events exhaust) = {F[0]:.4f})")
        lines.append(f"severity law w (Kyrgyz): {np.round(np.asarray(lam_K) / L_K, 4)}  log-concave: {logconcave(np.asarray(lam_K) / L_K)}")
        open("capped_logconcave.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    if which in ("random", "both"):
        rng = np.random.default_rng(2026); rates = (0.001, 0.01, 0.05, 0.1, 0.3, 1.0); lines = []
        for c in (2, 3, 4):
            bad, ex = 0, None
            for _ in range(4000):
                w = rng.dirichlet(np.ones(c)); nu = rates[rng.integers(len(rates))]; F = F_of(nu, w, c)
                if not logconcave(F):
                    bad += 1; ex = ex or (np.round(w, 3), nu, np.round(F, 4))
            lines.append(f"c={c}: {bad}/4000 random severity laws give a non-log-concave F;  example: "
                         + (f"w={ex[0]}, own rate {ex[1]}, F={ex[2]}" if ex else "none"))
        F = F_of(0.001, np.array([0.99, 0, 0, 0.01]), 4)
        lines.append(f"constructed: mostly unit steps, 1% four-step, rare own events: F = {np.round(F, 4)}  log-concave: {logconcave(F)}")
        for w in ([1, 0, 0, 0], [0.4, 0.14, 0.16, 0.3], [0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25], [0, 0, 0, 1]):
            ok = all(logconcave(F_of(nu, np.array(w, float), 4)) for nu in rates)
            lines.append(f"w = {w}  log-concave for own rates 0.001-1: {ok}")
        open("severity_logconcave.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

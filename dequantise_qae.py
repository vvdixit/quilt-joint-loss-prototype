#!/usr/bin/env python3
"""
dequantise_qae.py -- exact classical reproduction of the benchmark problems in three
quantum-amplitude-estimation (QAE) credit-risk papers, and classical scaling far beyond
what their qubit encodings could load.

  [E] Egger, Garcia Gutierrez, Cahue Mestre & Woerner, arXiv:1907.03044 (+ Qiskit Finance
      credit-risk tutorial, which implements the paper's K=2 example)
  [T] Tang et al., "Quantum computation for pricing the collateralized debt obligations",
      arXiv:2008.04110
  [D] Dri, Giusto, Aita & Montrucchio, "Towards practical quantum credit risk analysis",
      arXiv:2212.07125

Two classical evaluations of every reported quantity:
  (a) "circuit model": the latent factor exactly as the state-preparation circuit loads it
      (2^n_z grid points on [-z_max, z_max], weights = normalised pdf at the grid points,
      conditional default probabilities from the first-order (linear-in-z) rotation angles
      of Qiskit's GaussianConditionalIndependenceModel), loss distribution exact;
  (b) "continuous model": the stated model (standard-normal factor(s), exact p_k(z)),
      integrated by Gauss-Hermite quadrature (small benchmarks) or by tail-adaptive
      composite Gauss-Legendre (large K, see scaling section), with the conditional loss
      distribution computed exactly by the Andersen-Sidenius-Basu (Poisson-binomial)
      recursion on integer loss units.

NumPy/SciPy only, single thread.  Output -> dequantise_qae.txt
"""
import os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import sys
import time
import itertools
import numpy as np
from scipy.special import ndtr, ndtri, roots_hermitenorm, roots_legendre
from scipy.stats import norm, norminvgauss

T0 = time.perf_counter()
BUDGET_S = 420.0            # stop optional scaling runs beyond this wall-clock
OUTFILE = os.environ.get("DQ_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "dequantise_qae.txt")
_LINES = []


def say(s=""):
    print(s, flush=True)
    _LINES.append(s)


def elapsed():
    return time.perf_counter() - T0


# ----------------------------------------------------------------------------------------
# Exact conditional loss distribution (ASB recursion on integer loss units), many factor
# nodes at once.  Layout (cap+2, n): rows = loss units 0..cap, last row = P(L > cap).
# ----------------------------------------------------------------------------------------
def cond_dist(P, lam, cap):
    K, n = P.shape
    D = np.zeros((cap + 2, n))
    D[0] = 1.0
    buf = np.empty((cap + 1, n))
    Q = 1.0 - P
    top = 0
    for k in range(K):
        l = int(lam[k])
        p = P[k]
        if top + l > cap:
            lo = max(cap - l + 1, 0)
            if lo <= top:
                D[cap + 1] += p * D[lo:top + 1].sum(axis=0)
            newtop = cap
        else:
            newtop = top + l
        mlen = newtop + 1 - l
        if mlen > 0:
            np.multiply(D[:mlen], p, out=buf[:mlen])
        D[:top + 1] *= Q[k]
        if mlen > 0:
            D[l:newtop + 1] += buf[:mlen]
        top = newtop
    return D


TAIL_EPS = 1e-20
_LOGT = math.log(1.0 / TAIL_EPS)


def bern_t(s, b):
    """Bernstein: P(|L - m| >= t) <= 2*TAIL_EPS for a sum of independent terms bounded by b."""
    B = 2.0 * _LOGT * b / 3.0
    return 0.5 * B + np.sqrt(0.25 * B * B + 2.0 * _LOGT * s * s)


def evaluate(w, pd_fn, lam, window, sl_levels=(), max_cells=3.0e6):
    """
    Mixture over factor nodes j (weights w_j) of conditionally independent Bernoulli losses
    lam_k * X_k with P(X_k=1 | node j) = pd_fn(idx)[k, j].
    Returns exact CDF on the integer window [x_lo, x_hi], stop-loss E[(L-a)^+] for any a in
    the window and for the extra levels sl_levels, E[L], and work counters.
    Nodes whose conditional loss is (by Bernstein, to 1e-20) entirely below / above the
    levels of interest are handled analytically (CDF = 1 / 0, stop-loss = 0 / m_j - a).
    """
    n = len(w)
    K = len(lam)
    lam = np.asarray(lam, dtype=np.int64)
    Lmax = int(lam.sum())
    b = float(lam.max())
    m = np.empty(n)
    s2 = np.empty(n)
    step = max(1, int(2.0e6 // max(K, 1)))
    for i0 in range(0, n, step):
        idx = np.arange(i0, min(n, i0 + step))
        P = pd_fn(idx)
        m[idx] = lam @ P
        s2[idx] = (lam.astype(float) ** 2) @ (P * (1.0 - P))
    t = bern_t(np.sqrt(s2), b)
    x_lo, x_hi = int(window[0]), int(window[1])
    G1 = m + t < x_lo
    B1 = m - t > x_hi
    W1 = ~(G1 | B1)
    need = np.where(W1, float(x_hi), -1.0)
    lev = [a for a in sl_levels if 0 < a < Lmax]
    Wa = {}
    for a in lev:
        Wa[a] = (m + t >= a) & (m - t <= a)
        need = np.where(Wa[a], np.maximum(need, a), need)
    rec = np.where(need >= 0)[0]
    cap = np.minimum(np.minimum(Lmax, np.ceil(m + t)), np.floor(need) + 1).astype(np.int64)
    cap = np.maximum(cap, 1)
    PMF1 = np.zeros(x_hi + 2)
    PMFa = {a: np.zeros(int(math.floor(a)) + 1) for a in lev}
    cells = 0.0
    order = rec[np.argsort(-cap[rec])]
    i = 0
    while i < len(order):
        cmax = int(cap[order[i]])
        j = i
        while (j < len(order) and cap[order[j]] >= 0.7 * cmax
               and (j - i + 1) * (cmax + 2) <= max_cells and (j - i + 1) * K <= 4.0e6):
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        D = cond_dist(pd_fn(idx), lam, cmax)
        cells += float(K) * (cmax + 1) * len(idx)
        w1 = np.where(W1[idx], w[idx], 0.0)
        c = min(cmax, x_hi) + 1
        PMF1[:c] += D[:c] @ w1
        for a in lev:
            wa = np.where(Wa[a][idx], w[idx], 0.0)
            if wa.any():
                fa = int(math.floor(a)) + 1
                assert cmax + 1 >= min(fa, Lmax + 1)
                PMFa[a][:min(fa, cmax + 1)] += D[:min(fa, cmax + 1)] @ wa
        i = j
    res = dict(m=m, t=t, w=w, Lmax=Lmax, x_lo=x_lo, x_hi=x_hi, EL=float(w @ m),
               wsum=float(w.sum()), n_nodes=n, n_rec=len(rec), cells=cells)
    res["wG1"] = float(w[G1].sum())
    res["B1_w"] = float(w[B1].sum())
    res["B1_wm"] = float(w[B1] @ m[B1])
    res["W1_w"] = float(w[W1].sum())
    res["W1_wm"] = float(w[W1] @ m[W1])
    res["PMF1"] = PMF1
    # stop-loss at extra levels
    SLa = {}
    for a in lev:
        G = m + t < a
        B = m - t > a
        Wm = Wa[a]
        l = np.arange(len(PMFa[a]))
        part = float(np.clip(a - l, 0, None) @ PMFa[a])
        SLa[a] = float(w[B] @ (m[B] - a)) + float(w[Wm] @ (m[Wm] - a)) + part
    for a in sl_levels:
        if a >= Lmax:
            SLa[a] = 0.0
        elif a <= 0:
            SLa[a] = res["EL"] - a
    res["SLa"] = SLa
    return res


def cdf_at(res, x):
    """P(L <= x) for integer x in window (exact up to the 1e-20 tail bounds)."""
    x = int(x)
    assert res["x_lo"] <= x <= res["x_hi"]
    return res["wG1"] + float(res["PMF1"][:x + 1].sum())


def sl_at(res, v):
    """E[(L - v)^+] for v in window."""
    l = np.arange(len(res["PMF1"]))
    part = float(np.clip(v - l, 0, None) @ res["PMF1"])
    return (res["B1_wm"] - v * res["B1_w"]) + (res["W1_wm"] - v * res["W1_w"]) + part


def var_es(res, alpha):
    """VaR_alpha = min{x: P(L<=x) >= alpha}; ES (Acerbi-Tasche) and the Qiskit-tutorial
    CVaR = E[L | L > VaR].  Returns (VaR, P(L<=VaR), CVaR_strict, ES) in loss units."""
    F = res["wG1"] + np.cumsum(res["PMF1"][:res["x_hi"] + 1])
    xs = np.arange(res["x_hi"] + 1)
    ok = (xs >= res["x_lo"]) & (F >= alpha - 1e-13)
    if not ok.any():
        return None
    v = int(xs[ok][0])
    if v == res["x_lo"] and res["x_lo"] > 0:
        return None                     # VaR may lie below the window
    Fv = float(F[v])
    slv = sl_at(res, v)
    tail = 1.0 - Fv
    cvar_strict = v + slv / tail if tail > 1e-300 else float("nan")
    es = v + slv / (1.0 - alpha)
    return v, Fv, cvar_strict, es


def tranche_els(res, tranches, EL):
    out = []
    for a, d in tranches:
        sa = res["SLa"][a] if a > 0 else EL - a
        sd = res["SLa"][d]
        out.append(sa - sd)
    return out


# ----------------------------------------------------------------------------------------
# Conditional default probabilities
# ----------------------------------------------------------------------------------------
def lin_params(p0, rho, F=ndtr, Finv=ndtri, f=norm.pdf):
    """Qiskit GaussianConditionalIndependenceModel first-order rotation: theta(z) = offset + slope*z,
    p(z) = sin^2(theta/2)."""
    p0 = np.asarray(p0, float)
    rho = np.asarray(rho, float)
    psi = Finv(p0) / np.sqrt(1 - rho)
    slope = -np.sqrt(rho) / np.sqrt(1 - rho) * f(psi) / np.sqrt(1 - F(psi)) / np.sqrt(F(psi))
    offset = 2 * np.arcsin(np.sqrt(F(psi)))
    return slope, offset


def pd_exact(p0, rho, y, F=ndtr, Finv=ndtri):
    """y: (K, n) factor values felt by each name."""
    c = Finv(np.asarray(p0, float))[:, None]
    r = np.asarray(rho, float)[:, None]
    return F((c - np.sqrt(r) * y) / np.sqrt(1 - r))


def pd_linear(p0, rho, y, F=ndtr, Finv=ndtri, f=norm.pdf):
    s, o = lin_params(p0, rho, F, Finv, f)
    return np.sin((o[:, None] + s[:, None] * y) / 2) ** 2


def grid(nz, zmax, pdf=norm.pdf):
    z = np.linspace(-zmax, zmax, 2 ** nz)
    w = pdf(z)
    return z, w / w.sum()


def gh(n):
    x, wt = roots_hermitenorm(n)
    return x, wt / wt.sum()


def full_window(lam):
    return (0, int(np.sum(lam)))


def summary_line(res, alphas, unit=1.0):
    out = []
    for a in alphas:
        r = var_es(res, a)
        out.append(r)
    return out


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if abs(x) >= 1e5 or (abs(x) < 1e-3 and x != 0):
        return "%.4e" % x
    return ("%." + str(nd) + "f") % x


# ========================================================================================
say("=" * 96)
say("dequantise_qae.py -- exact classical evaluation of QAE credit-risk benchmarks")
say("numpy %s, scipy %s, python %s; threads forced to 1 (OMP/VECLIB/OPENBLAS)" % (
    np.__version__, __import__("scipy").__version__, sys.version.split()[0]))
say("Tail bound used for analytic shortcuts / truncation: %g per node and side (Bernstein)" % TAIL_EPS)
say("=" * 96)

# ========================================================================================
# [E] Egger et al. 2019 / Qiskit Finance tutorial
# ========================================================================================
say("\n[E] Egger, Garcia Gutierrez, Cahue Mestre & Woerner, arXiv:1907.03044")
say("Model (paper Table 1; grid from the Qiskit Finance tutorial which implements it):")
say("  K=2, lambda=(1,2), p0=(0.15,0.25), rho=(0.10,0.05), n_Z=2 qubits, z_max=2 (grid -2,-2/3,2/3,2),")
say("  n_S=2, alpha=95%; p_k(z) loaded through the first-order (linear) rotation angle.")
E_p0, E_rho, E_lam = [0.15, 0.25], [0.10, 0.05], np.array([1, 2])
zE, wE = grid(2, 2.0)
sl_, of_ = lin_params(E_p0, E_rho)
say("  rotation offset/slope per asset (rad, z in N(0,1) units): " +
    ", ".join("%.5f/%.5f" % (o, s) for o, s in zip(of_, sl_)))
t = time.perf_counter()
resE_lin = evaluate(wE, lambda idx: pd_linear(E_p0, E_rho, np.tile(zE[idx], (2, 1))), E_lam,
                    full_window(E_lam), sl_levels=[2.0, 3.0])
resE_ex = evaluate(wE, lambda idx: pd_exact(E_p0, E_rho, np.tile(zE[idx], (2, 1))), E_lam,
                   full_window(E_lam), sl_levels=[2.0, 3.0])
zg, wg = gh(96)
resE_c = evaluate(wg, lambda idx: pd_exact(E_p0, E_rho, np.tile(zg[idx], (2, 1))), E_lam,
                  full_window(E_lam), sl_levels=[2.0, 3.0])
tE = time.perf_counter() - t
pmf_lin = resE_lin["PMF1"][:4]
say("  (a) circuit-model loss pmf P(L=0..3) = " + ", ".join("%.6f" % v for v in pmf_lin))
rows = []
for lab, res in (("(a) circuit grid, linear rot.", resE_lin), ("(a') same grid, exact p(z)", resE_ex),
                 ("(b) continuous, GH-96", resE_c)):
    v95 = var_es(res, 0.95)
    v999 = var_es(res, 0.999)
    rows.append((lab, res["EL"], v95, v999))
say("  %-30s %8s %6s %10s %12s %10s | %7s %10s" % ("", "E[L]", "VaR95", "P[L<=VaR]", "CVaR(L>VaR)", "ES95",
                                                  "VaR99.9", "ES99.9"))
say("  %-30s %8s %6s %10s %12s %10s |" % ("reported (tutorial, statevector)", "0.6409", "2", "0.9591", "3.0000", "-"))
for lab, el, v, v2 in rows:
    say("  %-30s %8.4f %6d %10.4f %12.4f %10.4f | %7d %10.4f" % (lab, el, v[0], v[1], v[2], v[3], v2[0], v2[3]))
say("  exact E[L] of the continuous model = sum lambda_k p0_k = %.4f (GH-96 gives %.12f)" % (0.15 + 0.5, resE_c["EL"]))
# objective-encoding biases (Qiskit LinearAmplitudeFunction, rescaling factor c=0.25)
c = 0.25
L = np.arange(4)
P1 = float(pmf_lin @ np.sin(np.pi / 4 * (1 - c) + np.pi * c * (L / 3.0) / 2) ** 2)
post = (P1 - 0.5 + np.pi * c / 4) * 2 / (np.pi * c) * 3.0
say("  E[L] objective qubit, c_approx=0.25: P1 = %.4f, post-processed = %.4f"
    "  [tutorial: 0.3906 / 0.6640] -> +%.4f bias from the sin^2 linearisation" % (P1, post, post - resE_lin["EL"]))
fcv = np.clip(L - 2, 0, None) / 1.0
P1c = float(pmf_lin @ np.sin(np.pi / 4 * (1 - c) + np.pi * c * fcv / 2) ** 2)
val = (P1c - 0.5 + np.pi * c / 4) * 2 / (np.pi * c) * 1.0
for phat in (0.960, 0.9593):
    say("  CVaR objective, c_approx=0.25, normalised by QAE P[L<=2]=%.4f: CVaR_est = %.4f" % (phat, val / (1 - phat) + 2))
say("    [tutorial: 3.3021 (statevector of encoded circuit, normalised by its bisection estimate 0.960 printed to 3 dp),"
    " 3.3836 (IQAE); exact 3.0000]")
say("  Reported QAE (tutorial v0.1-0.3, IQAE eps=0.01, alpha=0.05): E[L]=0.6733 CI[0.6587,0.6878]; "
    "P[L<=2]=0.9593 CI[0.9582,0.9604]; VaR=2.")
say("  NOTE later tutorial versions print 'exact' E[L]=0.6396/P=0.9570 (stable/0.3) and 0.6641/0.9521 (main):")
say("       these come from a shot-based Sampler, i.e. they are noisy estimates, not exact values.")
say("  Paper's qubit count: A on n_Z+K+n_S+1 = 7 qubits; +1 ancilla +m=4 evaluation qubits = 12; 2^4=16 samples.")
nT_A = (26 + 28 * 10) + 20 * (math.floor(math.log2(30)) + math.floor(math.log2(30 / 3)) + 7) + \
       (2 * math.floor(math.log2(30 - 1)) + 9)
say("  Paper Sec.V check (K=2^20, n_Z=10, n_S=30, m=10): T-depth(A) = %d (paper ~600); total "
    "n_S(2^(m+1)-1)T_A = %.3e (paper ~37e6); A-calls = %d" % (nT_A, 30 * (2 ** 11 - 1) * nT_A, 30 * (2 ** 11 - 1)))
eps10 = 2 * np.pi * math.sqrt(0.999 * 0.001) / 2 ** 10 + np.pi ** 2 / 2 ** 20
say("  Paper Eq.(6)/(7) at m=10, alpha=99.9%%: error bound = %.3e = %.3f %%-points (paper states 0.06 %%-points)"
    % (eps10, 100 * eps10))
say("  time for all [E] evaluations: %.3f s" % tE)

# ========================================================================================
# [T] Tang et al. CDO
# ========================================================================================
say("\n[T] Tang et al., arXiv:2008.04110 (CDO tranches)")
say("Model (Tables 1-2): K=4, lambda=(2,2,1,2), p0=(0.3,0.1,0.2,0.1), gamma=(0.05,0.15,0.10,0.05) used as rho")
say("  in p(z)=F((F^-1(p0)-sqrt(gamma) z)/sqrt(1-gamma)); n_z=4 qubits on [-3,3] (16 points), n_s=3;")
say("  tranches [0,1],[1,2],[2,7]; linear-rotation p(z) (verified: their Fig.A5b angle 1.66975-0.3472x is")
T_p0, T_g, T_lam = [0.3, 0.1, 0.2, 0.1], [0.05, 0.15, 0.10, 0.05], np.array([2, 2, 1, 2])
s3, o3 = lin_params([0.3], [0.05])
say("  reproduced: n_z=2,[-3,3] -> offset %.5f, slope/step %.4f)." % (o3[0] - s3[0] * 3, s3[0] * 2))
TR = [(0.0, 1.0), (1.0, 2.0), (2.0, 7.0)]
lev_T = [1.0, 2.0, 7.0]
zT, wT = grid(4, 3.0)
NIG_A, NIG_B, NIG_MU, NIG_D = 1.6771, 0.75, -0.6, 1.2
nig_stated = norminvgauss(NIG_A * NIG_D, NIG_B * NIG_D, loc=NIG_MU, scale=NIG_D)   # mean0 var1 skew1 kurt6
nig_loaded = norminvgauss(NIG_A, -NIG_B, loc=-NIG_MU, scale=NIG_D)              # matches their Fig.3b bars
zTn, wTn = grid(4, 3.0, pdf=nig_loaded.pdf)
say("  NIG: stated params (alpha=1.6771,beta=0.75,mu=-0.6,delta=1.2) give mean/var/skew/exkurt = " +
    "/".join("%.3f" % float(v) for v in nig_stated.stats("mvsk")))
say("       but their Fig.3b bars (0.007..0.188..0.001) are reproduced only by scipy norminvgauss(a=1.6771,")
say("       b=-0.75, loc=0.6, scale=1.2), i.e. raw (alpha,beta) passed as scipy (a,b) and mirrored: "
    "mean/var/skew/exkurt = " + "/".join("%.3f" % float(v) for v in nig_loaded.stats("mvsk")))
say("       loaded grid weights: " + " ".join("%.3f" % v for v in wTn))


def tang_eval(z, w, kind, F=ndtr, Finv=ndtri, f=norm.pdf):
    if kind == "lin":
        fn = lambda idx: pd_linear(T_p0, T_g, np.tile(z[idx], (4, 1)), F, Finv, f)
    else:
        fn = lambda idx: pd_exact(T_p0, T_g, np.tile(z[idx], (4, 1)), F, Finv)
    r = evaluate(w, fn, T_lam, full_window(T_lam), sl_levels=lev_T)
    return r, tranche_els(r, TR, r["EL"])


def nig_cdf_factory(dist):
    xs = np.linspace(-80, 80, 160001)
    pdf = dist.pdf(xs)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(xs))])
    cdf /= cdf[-1]
    F = lambda x: np.interp(x, xs, cdf)
    Finv = lambda q: np.interp(q, cdf, xs)
    return F, Finv, dist.pdf


t = time.perf_counter()
out_T = []
rG, trG = tang_eval(zT, wT, "lin")
out_T.append(("(a) Gaussian, circuit grid, linear rot.", rG, trG))
r, tr = tang_eval(zT, wT, "exact")
out_T.append(("(a') Gaussian, same grid, exact p(z)", r, tr))
zg, wg = gh(96)
r, tr = tang_eval(zg, wg, "exact")
out_T.append(("(b) Gaussian continuous, GH-96", r, tr))
r, tr = tang_eval(zTn, wTn, "lin")
out_T.append(("(a) NIG as loaded, Phi link, linear", r, tr))
Fn, Fni, fn_ = nig_cdf_factory(nig_loaded)
r, tr = tang_eval(zTn, wTn, "lin", Fn, Fni, fn_)
out_T.append(("(a) NIG as loaded, NIG link, linear", r, tr))
# continuous NIG: composite Gauss-Legendre over [-70, 70]
xg, wgl = roots_legendre(8)
edges = np.linspace(-70, 70, 561)
zc = ((edges[1:] + edges[:-1]) / 2)[:, None] + ((edges[1:] - edges[:-1]) / 2)[:, None] * xg[None, :]
wc = ((edges[1:] - edges[:-1]) / 2)[:, None] * wgl[None, :]
zc = zc.ravel()
for lab, dist in (("stated", nig_stated), ("as loaded", nig_loaded)):
    wd = (wc.ravel() * dist.pdf(zc))
    mass = wd.sum()
    wd = wd / mass
    r, tr = tang_eval(zc, wd, "exact")
    out_T.append(("(b) NIG %s, Phi link, continuous" % lab, r, tr))
    Fn, Fni, fn_ = nig_cdf_factory(dist)
    r, tr = tang_eval(zc, wd, "exact", Fn, Fni, fn_)
    out_T.append(("(b) NIG %s, NIG link, continuous" % lab, r, tr))
tT = time.perf_counter() - t
say("  %-40s %8s %8s %8s %8s | spreads E/N" % ("", "E[L]", "Equity", "Mezz", "Senior"))
say("  %-40s %8s %8s %8s %8s | 52.0%%, 41.7%%, 4.76%%" % ("reported IQAE (eps=0.002, alpha=0.05)", "-",
                                                         "0.520", "0.417", "0.238"))
say("  %-40s %8s %8s %8s %8s |" % ("reported matrix Gauss (c->0,Fig.A12a)", "-", "~0.520", "~0.416", "0.2301"))
say("  %-40s %8s %8s %8s %8s |" % ("reported 'matrix' NIG", "-", "~0.52", "~0.42", "0.2233"))
for lab, r, tr in out_T:
    say("  %-40s %8.4f %8.4f %8.4f %8.4f | %.1f%%, %.1f%%, %.2f%%" % (lab, r["EL"], tr[0], tr[1], tr[2],
                                                                    100 * tr[0], 100 * tr[1], 100 * tr[2] / 5))
# encoding bias of the tranche objective (Aqua/Qiskit c_approx convention; Tang's Eq.(8)-(10))
pmfG = rG["PMF1"][:8]
Lg = np.arange(8)
say("  Tranche objective encoding (Qiskit c_approx convention) applied to (a) Gaussian circuit pmf:")
for c in (1e-4, 0.01, 0.1, 0.5):
    est = []
    for a, d in TR:
        fh = np.clip(np.minimum(Lg, d) - a, 0, None) / (d - a)
        P1 = float(pmfG @ np.sin(np.pi / 4 * (1 - c) + np.pi * c * fh / 2) ** 2)
        est.append((P1 - 0.5 + np.pi * c / 4) * 2 / (np.pi * c) * (d - a))
    say("    c_approx=%-6g -> equity %.4f, mezz %.4f, senior %.4f" % (c, *est))
say("    [their Fig.A12a: senior ~0.230 flat for c<=0.05, ~0.24 at c=0.1, ~0.45 at c=0.5; equity/mezz ~0.52/0.42]")
say("  IQAE error on the amplitude eps maps to tranche-loss error eps*2N/(pi*c): eps=0.002, c=0.1 ->"
    " +-%.4f (equity/mezz, N=1), +-%.4f (senior, N=5)." % (0.002 * 2 / (np.pi * 0.1), 0.002 * 10 / (np.pi * 0.1)))
say("  Qubits (our count from their operators, not stated in paper): n_z+n_x+(2n_s-1)+comparator+objective = %d"
    % (4 + 4 + 5 + 1 + 1))
say("  time for all [T] evaluations: %.3f s" % tT)

# ========================================================================================
# [D] Dri et al. multi-factor
# ========================================================================================
say("\n[D] Dri, Giusto, Aita & Montrucchio, arXiv:2212.07125 (two-factor model, non-integer LGD)")
say("Model (Table 1): K=2, LGD=(1000.5, 2000.5), p0=(0.15,0.25), rho=(0.10,0.05), alpha_k=(0.35,0.20),(0.10,0.25);")
say("  R=2 factors, n_z=2 qubits each; theta_k = offset_k + slope_k*sum_i alpha_ki z_i (multiple-rotations variant);")
D_p0, D_rho = [0.15, 0.25], [0.10, 0.05]
D_A = np.array([[0.35, 0.20], [0.10, 0.25]])
D_unit = 0.5
D_lam = np.array([2001, 4001])           # LGD / 0.5: exact lattice
sD, oD = lin_params(D_p0, D_rho)
zmaxD = 2.0
off_circ = oD + sD * D_A.sum(1) * (-zmaxD)
say("  z_max inferred from their Fig.6 circuit: U3 angles %.3f, %.3f (Fig.6: 0.993, 1.15) with z_max=2;" %
    tuple(off_circ))
step = sD[:, None] * D_A * (2 * zmaxD / 3)
say("  per-bit controlled-rotation angles (bit0) = " + ", ".join("%.4f" % abs(v) for v in step.ravel()) +
    "  (Fig.6 half-angles x2: 0.0993, 0.0567, 0.0224, 0.0559)")
z1, w1 = grid(2, zmaxD)
ZD = np.array(list(itertools.product(z1, z1)))
WD = np.array([a * b for a, b in itertools.product(w1, w1)])


def dri_pd(Z, kind):
    y = D_A @ Z.T
    return pd_linear(D_p0, D_rho, y) if kind == "lin" else pd_exact(D_p0, D_rho, y)


t = time.perf_counter()
out_D = []
for lab, Z, W, kind in (("(a) circuit grid 4x4, linear rot.", ZD, WD, "lin"),
                        ("(a') same grid, exact p(z)", ZD, WD, "exact")):
    r = evaluate(W, lambda idx, Z=Z, kind=kind: dri_pd(Z[idx], kind), D_lam, full_window(D_lam))
    out_D.append((lab, r))
xg2, wg2 = gh(48)
ZC = np.array(list(itertools.product(xg2, xg2)))
WC = np.array([a * b for a, b in itertools.product(wg2, wg2)])
keep = WC > 1e-18
r = evaluate(WC[keep] / WC[keep].sum(), lambda idx: dri_pd(ZC[keep][idx], "exact"), D_lam, full_window(D_lam))
out_D.append(("(b) continuous, tensor GH 48x48", r))
tD = time.perf_counter() - t
anal = sum(l * ndtr(ndtri(p) / math.sqrt(1 - rh + rh * float(a @ a)))
           for l, p, rh, a in zip([1000.5, 2000.5], D_p0, D_rho, D_A))
say("  %-34s %9s %8s %8s %8s %8s %9s %9s" % ("", "E[L]", "P[0]", "P[<=1000.5]", "P[<=2000.5]", "VaR95", "CVaR(L>V)",
                                           "ES95"))
say("  %-34s %9s %8s %8s %8s %8s %9s %9s" % ("reported (read off Figs.4-5)", "~630", "~0.651", "~0.755", "~0.966",
                                           "2000.5", "-", "-"))
for lab, r in out_D:
    F = np.cumsum(r["PMF1"])
    v = var_es(r, 0.95)
    say("  %-34s %9.3f %8.4f %8.4f %11.4f %11.1f %9.1f %9.1f" % (lab, r["EL"] * D_unit, F[0], F[2001], F[4001],
                                                                v[0] * D_unit, v[2] * D_unit, v[3] * D_unit))
say("  continuous E[L] analytic = sum LGD_k Phi(Phi^-1(p0_k)/sqrt(1-rho_k+rho_k|alpha_k|^2)) = %.6f" % anal)
say("  Reported QAE: IQAE eps=0.002, 99% confidence, ~50,000 quantum samples; 9 qubits (= R n_z + 2K + 1).")
say("  time for all [D] evaluations: %.3f s" % tD)

# ========================================================================================
# SCALING
# ========================================================================================
say("\n" + "=" * 96)
say("SCALING: heterogeneous portfolios, same targets, single thread")
say("=" * 96)
say("Portfolio (seed 2026): p0 ~ logU[0.002,0.05], rho ~ U[0.05,0.30], LGD lambda ~ U{1,2} loss units")
say("Targets: E[L]; VaR, ES (and Qiskit CVaR=E[L|L>VaR]) at 95% and 99.9%; Tang tranches at the same fractions")
say("of total LGD as their [0,1],[1,2],[2,7]-of-7 structure, i.e. [0,1/7],[1/7,2/7],[2/7,1] x sum(lambda).")
say("(a) circuit model: Tang encoding n_z=4 qubits on [-3,3] (16 points), exact p(z_i) at the grid points.")
say("(b) continuous model: composite 8-pt Gauss-Legendre in z on [-8.5,8.5], panel width <= kappa * s(z)/|m'(z)|")
say("    (s = conditional sd, m' = d E[L|z]/dz) wherever the conditional bulk overlaps a target level, <=0.25")
say("    elsewhere; nodes whose conditional loss is (Bernstein, 1e-20) entirely below/above all target levels are")
say("    integrated analytically.  Gauss-Hermite with fixed n is NOT adequate at large K: P(L<=x|z) becomes a")
say("    near-step in z of width ~ s/m' ~ K^-1/2, finer than the GH node spacing in the tail (shown in column GH96).")


def make_portfolio(K, seed=2026):
    rng = np.random.default_rng(seed + K)
    p0 = np.exp(rng.uniform(np.log(0.002), np.log(0.05), K))
    rho = rng.uniform(0.05, 0.30, K)
    lam = rng.integers(1, 3, K)
    return p0, rho, lam


def msd_slope(p0, rho, lam, z):
    c = ndtri(p0)[:, None]
    r = rho[:, None]
    m = np.zeros(len(z))
    s2 = np.zeros(len(z))
    dm = np.zeros(len(z))
    lamf = lam.astype(float)
    for i0 in range(0, len(z), 200):
        zz = z[i0:i0 + 200][None, :]
        u = (c - np.sqrt(r) * zz) / np.sqrt(1 - r)
        P = ndtr(u)
        m[i0:i0 + 200] = lamf @ P
        s2[i0:i0 + 200] = (lamf ** 2) @ (P * (1 - P))
        dm[i0:i0 + 200] = lamf @ (-np.sqrt(r / (1 - r)) * norm.pdf(u))
    return m, np.sqrt(s2), dm


def adaptive_nodes(p0, rho, lam, windows, zA=8.5, hmax=0.25, npts=8):
    zg = np.linspace(-zA, zA, 3401)
    m, s, dm = msd_slope(p0, rho, lam, zg)
    t = bern_t(s, float(lam.max()))
    h = np.full_like(zg, hmax)
    for lo, hi, kap in windows:
        Wz = (m + t >= lo) & (m - t <= hi)
        h[Wz] = np.minimum(h[Wz], kap * np.maximum(s[Wz], 0.5) / np.maximum(np.abs(dm[Wz]), 1e-300))
    h = np.maximum(h, 2e-4)
    edges = [-zA]
    z = -zA
    while z < zA - 1e-12:
        hz = float(np.interp(z, zg, h))
        hz = min(hz, float(np.interp(min(z + hz, zA), zg, h)))
        z = min(z + hz, zA)
        edges.append(z)
    edges = np.array(edges)
    xg, wgl = roots_legendre(npts)
    mid = (edges[1:] + edges[:-1]) / 2
    half = (edges[1:] - edges[:-1]) / 2
    nodes = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
    wts = (half[:, None] * wgl[None, :]).ravel() * norm.pdf(nodes)
    return nodes, wts, (m, s, zg)


def var_window(m_of, s_of, alphas, Lmax, pad=8.0):
    lo, hi = [], []
    for a in alphas:
        za = ndtri(1 - a)
        mm, ss = m_of(za), s_of(za)
        lo.append(mm - pad * ss - 5)
        hi.append(mm + pad * ss + 5)
    return max(0, int(math.floor(min(lo)))), min(Lmax, int(math.ceil(max(hi))))


ALPHAS = (0.95, 0.999)


def scaled_targets(lam):
    Lsum = float(lam.sum())
    a1, a2 = Lsum / 7, 2 * Lsum / 7
    return [(0.0, a1), (a1, a2), (a2, Lsum)], [a1, a2, Lsum]


def run_continuous(p0, rho, lam, kap1=2.0, kap2=4.0, tries=4, hmax=0.25):
    K = len(lam)
    Lmax = int(lam.sum())
    trs, levs = scaled_targets(lam)
    zz = np.linspace(-8.5, 8.5, 3401)
    m, s, _ = msd_slope(p0, rho, lam, zz)
    mo = lambda z: float(np.interp(z, zz, m))
    so = lambda z: float(np.interp(z, zz, s))
    if K <= 100:
        win = (0, Lmax)
    else:
        win = var_window(mo, so, ALPHAS, Lmax)
    for _ in range(tries):
        nodes, wts, _ = adaptive_nodes(p0, rho, lam, [(win[0], win[1], kap1), (levs[0], levs[1], kap2)], hmax=hmax)
        y = lambda idx: np.broadcast_to(nodes[idx][None, :], (K, len(idx)))
        res = evaluate(wts, lambda idx: pd_exact(p0, rho, y(idx)), lam, win, sl_levels=levs)
        vs = [var_es(res, a) for a in ALPHAS]
        F_lo = cdf_at(res, win[0])
        F_hi = cdf_at(res, win[1])
        if (win[0] == 0 or F_lo < min(ALPHAS)) and F_hi >= max(ALPHAS) and all(v is not None for v in vs):
            return res, vs, tranche_els(res, trs, res["EL"]), len(nodes)
        width = win[1] - win[0] + 10
        win = (max(0, win[0] - width), min(Lmax, win[1] + width))
    raise RuntimeError("VaR window search failed")


def run_grid(p0, rho, lam, nz=4, zmax=3.0):
    K = len(lam)
    trs, levs = scaled_targets(lam)
    z, w = grid(nz, zmax)
    y = lambda idx: np.broadcast_to(z[idx][None, :], (K, len(idx)))
    res = evaluate(w, lambda idx: pd_exact(p0, rho, y(idx)), lam, (0, int(lam.sum())), sl_levels=levs)
    vs = [var_es(res, a) for a in ALPHAS]
    return res, vs, tranche_els(res, trs, res["EL"])


def run_gh(p0, rho, lam, n=96, win=None):
    K = len(lam)
    z, w = gh(n)
    y = lambda idx: np.broadcast_to(z[idx][None, :], (K, len(idx)))
    res = evaluate(w, lambda idx: pd_exact(p0, rho, y(idx)), lam, win, sl_levels=[])
    return var_es(res, 0.999)


def nS_of(lam):
    return int(math.floor(math.log2(float(np.sum(lam))))) + 1


def egger_qubits(K, nS, nZ=10, m=10):
    base = nZ + K + nS + 1 + m + 1
    return base, base + nZ * (K - 1)


def tang_qubits(K, nS, nz=4):
    return nz + K + (2 * nS - 1) + 2


def dri_qubits(K, R=2, nz=2):
    return R * nz + 2 * K + 1


def qae_M_for(eps, a=0.999):
    """smallest M=2^m with Egger Eq.(6) bound 2 pi sqrt(a(1-a))/M + pi^2/M^2 <= eps"""
    m = 1
    while 2 * np.pi * math.sqrt(a * (1 - a)) / 2 ** m + np.pi ** 2 / 4 ** m > eps:
        m += 1
    return m


KS = [10, 100] if os.environ.get('DQ_QUICK') else [10, 100, 1000, 10000]
rows = []
for K in KS:
    p0, rho, lam = make_portfolio(K)
    t = time.perf_counter()
    rg, vg, trg = run_grid(p0, rho, lam)
    tg = time.perf_counter() - t
    t = time.perf_counter()
    rc, vc, trc, nn = run_continuous(p0, rho, lam)
    tc = time.perf_counter() - t
    chk = None
    if True:   # node-doubling convergence check at every K (not included in t(b))
        rc2, vc2, trc2, nn2 = run_continuous(p0, rho, lam, kap1=1.0, kap2=2.0, hmax=0.125)
        d = [abs(vc2[i][3] - vc[i][3]) / vc[i][3] for i in range(2)] + \
            [abs(trc2[i] - trc[i]) / max(abs(trc[i]), 1e-300) for i in range(3)]
        chk = (max(d), nn2, vc2[1][0] == vc[1][0] and vc2[0][0] == vc[0][0])
    ghv = None
    if elapsed() < BUDGET_S:
        try:
            ghv = run_gh(p0, rho, lam, 96, (rc["x_lo"], rc["x_hi"]))
        except Exception:
            ghv = None
    rows.append(dict(K=K, lam=lam, rg=rg, vg=vg, trg=trg, tg=tg, rc=rc, vc=vc, trc=trc, tc=tc, nn=nn, chk=chk,
                     ghv=ghv))
    say("  K=%-6d done: grid %.2fs, continuous %.2fs (%d nodes, %d recursed, %.2e cell-updates)%s   [elapsed %.0fs]"
        % (K, tg, tc, nn, rc["n_rec"], rc["cells"],
           "" if chk is None else "; refined (%d nodes): max rel diff ES/tranches %.1e, VaRs unchanged: %s" % (chk[1], chk[0], chk[2]),
           elapsed()))

say("\nTable S1. Exact values (loss units).  (a) = Tang 16-point circuit grid; (b) = continuous model.")
say("%6s %4s | %10s %8s %8s %11s %11s | %16s | %22s" % ("K", "", "E[L]", "VaR95", "VaR99.9", "ES95", "ES99.9",
                                                       "VaR99.9 GH-96", "tranche ELs (E/M/S)"))
for r in rows:
    for lab, res, vs, trs in (("(a)", r["rg"], r["vg"], r["trg"]), ("(b)", r["rc"], r["vc"], r["trc"])):
        gh_s = "" if lab == "(a)" else ("n/a" if r["ghv"] is None else "%d" % r["ghv"][0])
        say("%6d %4s | %10.4f %8d %8d %11.4f %11.4f | %16s | %s" % (
            r["K"], lab, res["EL"], vs[0][0], vs[1][0], vs[0][3], vs[1][3], gh_s,
            " / ".join(("<1e-15" if x == 0 else fmt(x)) for x in trs)))
say("  '<1e-15': every grid node's conditional loss lies below the attachment point to the 1e-20 Bernstein bound.")
say("  (b) E[L] equals sum lambda_k p0_k to rel. %.1e (largest K)." %
    abs(rows[-1]["rc"]["EL"] / float(rows[-1]["lam"] @ make_portfolio(KS[-1])[0]) - 1))

say("\nTable S2. Single-thread wall-clock vs the papers' quantum resources at the same K")
say("%6s | %8s %8s | %12s %13s | %8s | %8s %6s | %11s %11s %11s %11s" % (
    "K", "t(a) s", "t(b) s", "Egger qb", "Egger qb log", "Tang qb", "Dri qb", "Dri brk",
    "E A-calls m10", "E A-calls 1e-6", "T Q-calls", "D samples"))
m6 = qae_M_for(1e-6)
for r in rows:
    K = r["K"]
    nS = nS_of(r["lam"])
    eq = egger_qubits(K, nS)
    say("%6d | %8.2f %8.2f | %12d %13d | %8d | %8d %6s | %11.3e %11.3e %11.3e %11.3e" % (
        K, r["tg"], r["tc"], eq[0], eq[1], tang_qubits(K, nS), dri_qubits(K), "2^%d" % K,
        nS * (2 ** 11 - 1), nS * (2 ** (m6 + 1) - 1), 3 * np.pi / 0.002, 5e4 * nS))
say("  Egger qb    = n_Z+K+n_S+1+m+1 with n_Z=10, m=10 (their Sec.V); 'log' adds the n_Z(K-1) Z-copies of App.C")
say("               needed for their O(log K)-depth loading (adder/comparator ancillas not counted).")
say("  Tang qb     = n_z+K+(2n_s-1)+comparator+objective (n_z=4) - our count from their operator description.")
say("  Dri qb      = R n_z + 2K + 1 (R=2, n_z=2; their O(2K) width, =9 at K=2); 'brk' = number of loss values")
say("               (breakpoints) the LinearAmplitudeFunction must encode without the sum register: O(2^K) gates.")
say("  E A-calls   = n_S (2^(m+1)-1): Egger's own count for VaR (bisection over n_S bits), m=10 (paper's setting);")
say("               '1e-6' uses their Eq.(6) at alpha=99.9%% to reach additive CDF error 1e-6 -> m=%d." % m6)
say("  T Q-calls   = standard pi/eps per tranche, eps=0.002 (their IQAE setting), x3 tranches; Tang give no query")
say("               counts.  The tranche-loss error is eps*2N/(pi c), i.e. it grows linearly with tranche notional N.")
say("  D samples   = their ~50,000 quantum samples per CDF evaluation (eps=0.002, 99%) x n_S bisection steps")
say("               (lattice losses; for real-valued LGDs up to K steps).")
say("  None of these counts includes the circuit depth per oracle call, which grows with K (Egger: depth O(n_Z K)")
say("  or O(log K) with the ancilla copies; Dri: O(2^K)).")

# ----------------------------------------------------------------------------------------
# Multi-factor (Dri multiple-rotations model), increasing R
# ----------------------------------------------------------------------------------------
say("\nTable S3. Dri multi-factor model, heterogeneous unit-norm loadings alpha_k (seeded), R factors.")
say("  (a) circuit grid: n_z=2 qubits per factor, z_max=2 -> 4^R nodes, exact p(z) at nodes;")
say("  (b) continuous: tensor-product Gauss-Hermite with 6 nodes per factor (6^R nodes, weights<1e-16 pruned).")
say("  Each cell: E[L] / VaR99.9 / ES99.9 and wall-clock; cells predicted to exceed the budget are skipped.")
say("  Caveat: fixed tensor GH is accurate for small K only; at large K the step problem above applies per")
say("  factor direction, so (b) values there are indicative (timing is the point).")


def mf_portfolio(K, R, seed=7):
    p0, rho, lam = make_portfolio(K, seed=seed)
    rng = np.random.default_rng(seed * 1000 + K * 10 + R)
    A = rng.uniform(0.0, 1.0, (K, R))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    return p0, rho, lam, A


def mf_nodes(R, kind):
    if kind == "grid":
        z1, w1 = grid(2, 2.0)
    else:
        z1, w1 = gh(6)
    Z = np.array(list(itertools.product(z1, repeat=R)))
    W = np.prod(np.array(list(itertools.product(w1, repeat=R))), axis=1)
    keep = W > 1e-16 * W.max()
    return Z[keep], W[keep] / W[keep].sum()


def run_mf(K, R, kind):
    p0, rho, lam, A = mf_portfolio(K, R)
    Z, W = mf_nodes(R, kind)
    Lmax = int(lam.sum())
    fn = lambda idx: pd_exact(p0, rho, A @ Z[idx].T)
    res = evaluate(W, fn, lam, (0, Lmax))
    return res, var_es(res, 0.999), len(W)


rate = None
for r in rows:
    if r["K"] == 10000:
        rate = r["tc"] / max(r["rc"]["cells"], 1.0)
if rate is None:
    rate = 8e-9
say("  measured cost rate ~%.1f ns per (name x loss-unit x node) cell update" % (rate * 1e9))
say("%6s %3s %7s | %-40s | %-40s" % ("K", "R", "nodes", "(a) grid 4^R: E[L] / VaR99.9 / ES99.9 [s]",
                                     "(b) GH 6^R: E[L] / VaR99.9 / ES99.9 [s]"))
MF_BUDGET_CELL = 12.0
for K in KS:
    for R in range(2, 9):
        cells_out = []
        nodes_s = []
        for kind in ("grid", "gh"):
            nnodes = (4 if kind == "grid" else 6) ** R
            p0, rho, lam, A = mf_portfolio(K, R)
            # conservative prediction: every node recursed to E[L]-scale cap
            est_cap = min(lam.sum(), max(20.0, 6.0 * float(lam @ p0) + 60))
            pred = rate * nnodes * K * est_cap * 0.5
            if pred > MF_BUDGET_CELL or elapsed() + pred > BUDGET_S + 120 or (kind == "gh" and R > 6):
                cells_out.append("skipped (pred. %.0e s)" % pred)
                nodes_s.append(str(nnodes))
                continue
            t = time.perf_counter()
            res, v, nn = run_mf(K, R, kind)
            dt = time.perf_counter() - t
            nodes_s.append(str(nn))
            cells_out.append("%s / %d / %s [%.2f]" % (fmt(res["EL"]), v[0], fmt(v[3]), dt))
        say("%6d %3d %7s | %-40s | %-40s" % (K, R, "/".join(nodes_s), cells_out[0], cells_out[1]))
        if all(cx.startswith("skipped") for cx in cells_out):
            say("%6d     stops here (both quadratures predicted > %.0f s per cell)" % (K, MF_BUDGET_CELL))
            break

say("\nTotal wall-clock: %.1f s" % elapsed())
with open(OUTFILE, "w") as fh:
    fh.write("\n".join(_LINES) + "\n")
print("wrote", OUTFILE)

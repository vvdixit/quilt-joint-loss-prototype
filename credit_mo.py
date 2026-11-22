"""
Paper 1, credit application: a 125-name Marshall-Olkin portfolio with OVERLAPPING group shocks, priced exactly.

Bielecki, Cousin, Crepey & Herbertsson (2014) price CDX tranches with fatal group shocks by conditioning on which
groups fired (2^m terms), and restrict to a few nested groups because general groups are infeasible.  Here:
125 names = 3 regions x 10 sectors (cells of 4-5 names), with fatal shocks on the market (1), each region (3),
each sector (10) and each region-sector cell (30): 44 overlapping groups, 2^44 = 1.8e13 conditioning terms.
Each name defaults once (cap c = 1), so a group shock is an exact MPO of bond 2 (Theorem 2).  Ordering names
sector by sector, at most 6 groups straddle any cut (market, 3 regions, the sector, the cell): exact bond <= 64,
no truncation.

Marginals: each name's default intensity equals its CDS-implied intensity lambda_i = s_i / (1 - R); the
idiosyncratic intensity is lambda_i minus the group intensities, so group intensities change only dependence.
Targets: default-count distribution at T, expected tranche losses (equal notionals, R = 40%).
Validation: (a) dense enumeration at n = 12; (b) at n = 125 without the 30 cells, exact conditioning on the 14
remaining groups (2^14 terms) against the MPS; (c) Monte Carlo on the full 44-group model.
Calibration: recover the four group-type intensities from synthetic tranche quotes at 3, 5 and 7 years.
"""
import numpy as np, itertools, math, time, sys
from scipy.linalg import expm
from scipy.optimize import minimize
from tn_full import GMPS, shift
from cross_peril import apply_shock
R_REC = 0.4
TRANCHES = [(0.00, 0.03), (0.03, 0.07), (0.07, 0.10), (0.10, 0.15), (0.15, 0.30)]
X1 = shift(2, 1)

def portfolio(n_regions=3, n_sectors=10, per_cell=None, n=125, seed=7):
    """names ordered sector-major: (sector, region, k).  Returns region, sector, cell labels and CDS intensities."""
    cells = [(s, r) for s in range(n_sectors) for r in range(n_regions)]
    counts = np.full(len(cells), n // len(cells)); counts[: n - counts.sum()] += 1
    sector, region, cell = [], [], []
    for c, (s, r) in enumerate(cells):
        sector += [s] * counts[c]; region += [r] * counts[c]; cell += [c] * counts[c]
    rng = np.random.default_rng(seed)
    spreads = np.clip(np.exp(rng.normal(np.log(0.006), 0.6, n)), 0.002, 0.03)   # 20-300 bp, median 60 bp
    return np.array(region), np.array(sector), np.array(cell), spreads / (1 - R_REC)

def groups(region, sector, cell, theta, use_cells=True):
    lm, lr, ls, lc = theta; n = len(region); out = [(list(range(n)), lm)]
    out += [(list(np.nonzero(region == r)[0]), lr) for r in range(region.max() + 1)]
    out += [(list(np.nonzero(sector == s)[0]), ls) for s in range(sector.max() + 1)]
    if use_cells: out += [(list(np.nonzero(cell == c)[0]), lc) for c in range(cell.max() + 1)]
    return [(S, r) for S, r in out if r > 0 and len(S) > 1] + [(S, r) for S, r in out if r > 0 and len(S) == 1]

def build(lam, region, sector, cell, theta, T, use_cells=True):
    G = groups(region, sector, cell, theta, use_cells); n = len(lam)
    idio = lam.copy()
    for S, r in G:
        for i in S: idio[i] -= r
    assert (idio >= -1e-15).all(), "group intensities exceed a name's CDS intensity"
    psi = GMPS([2] * n)
    for i in range(n): psi.apply_local(i, expm(T * max(idio[i], 0) * (X1 - np.eye(2))))
    X = [X1] * n
    for S, r in G:
        if len(S) > 1: apply_shock_T(psi, S, r, X, T)
        else: psi.apply_local(S[0], expm(T * r * (X1 - np.eye(2))))
    return psi

def apply_shock_T(psi, S, r, X, T):
    import cross_peril
    old = cross_peril.T; cross_peril.T = T
    try: apply_shock(psi, S, r, 1.0, X, None)                 # exact: no compression
    finally: cross_peril.T = old

def count_dist(psi):
    v = np.ones((1, 1))
    for A in psi.A:
        S = v.shape[1]; new = np.zeros((A.shape[2], S + 1))
        new[:, :S] += A[:, 0, :].T @ v; new[:, 1:] += A[:, 1, :].T @ v; v = new
    return v[0]

def tranche_el(pN, n):
    L = (1 - R_REC) * np.arange(n + 1) / n
    return np.array([(pN * (np.minimum(np.maximum(L - a, 0), d - a) / (d - a))).sum() for a, d in TRANCHES])

# ------------------------------------------------------------------ baselines
def dense_count(lam, region, sector, cell, theta, T, use_cells=True):
    n = len(lam); G = groups(region, sector, cell, theta, use_cells)
    idio = lam - sum(np.isin(np.arange(n), S) * r for S, r in G)
    pN = np.zeros(n + 1)
    for fired in itertools.product([0, 1], repeat=len(G)):
        w = np.prod([1 - math.exp(-r * T) if f else math.exp(-r * T) for f, (S, r) in zip(fired, G)])
        dead = np.zeros(n, bool)
        for f, (S, r) in zip(fired, G):
            if f: dead[S] = True
        q = np.where(dead, 1.0, 1 - np.exp(-idio * T)); d = np.zeros(n + 1); d[0] = 1
        for qi in q: d[1:] = d[1:] * (1 - qi) + d[:-1] * qi; d[0] *= 1 - qi
        pN += w * d
    return pN

def conditioning_count(lam, region, sector, cell, theta, T, use_cells=False, chunk=2048):
    """exact conditioning on which group shocks fired (2^m terms), vectorised over configurations."""
    n = len(lam); G = [(S, r) for S, r in groups(region, sector, cell, theta, use_cells) if len(S) > 1]
    m = len(G); idio = lam - sum(np.isin(np.arange(n), S) * r for S, r in G)
    member = np.zeros((m, n), bool)
    for g, (S, r) in enumerate(G): member[g, S] = True
    pf = np.array([1 - math.exp(-r * T) for S, r in G]); qi = 1 - np.exp(-idio * T)
    pN = np.zeros(n + 1)
    for start in range(0, 2 ** m, chunk):
        idx = np.arange(start, min(start + chunk, 2 ** m))
        F = ((idx[:, None] >> np.arange(m)) & 1).astype(bool)                 # [c, m]
        w = np.prod(np.where(F, pf, 1 - pf), axis=1)
        dead = (F.astype(float) @ member.astype(float)) > 0                     # [c, n]
        q = np.where(dead, 1.0, qi[None, :]); d = np.zeros((len(idx), n + 1)); d[:, 0] = 1
        for i in range(n):
            d[:, 1:] = d[:, 1:] * (1 - q[:, i:i + 1]) + d[:, :-1] * q[:, i:i + 1]; d[:, 0] *= 1 - q[:, i]
        pN += w @ d
    return pN

def monte_carlo(lam, region, sector, cell, theta, T, paths=1_000_000, seed=0, batch=100_000):
    rng = np.random.default_rng(seed); n = len(lam); G = groups(region, sector, cell, theta, True)
    idio = lam - sum(np.isin(np.arange(n), S) * r for S, r in G)
    member = np.zeros((len(G), n), bool)
    for g, (S, r) in enumerate(G): member[g, S] = True
    pf = np.array([1 - math.exp(-r * T) for S, r in G]); counts = np.zeros(n + 1)
    for _ in range(paths // batch):
        F = rng.random((batch, len(G))) < pf
        dead = ((F.astype(np.float32) @ member.astype(np.float32)) > 0) | (rng.random((batch, n)) < 1 - np.exp(-idio * T))
        counts += np.bincount(dead.sum(1), minlength=n + 1)
    return counts / paths

THETA_TRUE = np.array([0.0004, 0.0006, 0.0010, 0.0008])          # market, region, sector, cell (per year)
MATURITIES = (3.0, 5.0, 7.0)

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    region, sector, cell, lam = portfolio()
    n = len(lam)
    if part in ("validate", "all"):
        r12, s12, c12, l12 = portfolio(n_regions=2, n_sectors=2, n=12)
        th = np.array([0.003, 0.004, 0.005, 0.004]) * 0.25
        e = count_dist(build(l12, r12, s12, c12, th, 5.0)); d = dense_count(l12, r12, s12, c12, th, 5.0)
        print(f"(a) n=12, 9 overlapping groups: max |MPS - enumeration| on the default-count distribution {np.abs(e - d).max():.1e}", flush=True)
        t0 = time.time(); psi = build(lam, region, sector, cell, THETA_TRUE, 5.0, use_cells=False); e = count_dist(psi); tm = time.time() - t0
        t0 = time.time(); c = conditioning_count(lam, region, sector, cell, THETA_TRUE, 5.0, use_cells=False); tc = time.time() - t0
        print(f"(b) n=125, 14 groups (market, regions, sectors): MPS bond {psi.max_bond}, {tm:.2f} s; conditioning on 2^14 "
              f"configurations {tc:.1f} s; max |diff| {np.abs(e - c).max():.1e}", flush=True)
        t0 = time.time(); psi = build(lam, region, sector, cell, THETA_TRUE, 5.0); e = count_dist(psi); tm = time.time() - t0
        mc = monte_carlo(lam, region, sector, cell, THETA_TRUE, 5.0)
        se = np.sqrt(mc * (1 - mc) / 1_000_000)
        z = np.abs(e - mc)[mc > 0] / np.maximum(se[mc > 0], 1e-300)
        print(f"(c) n=125, all 44 groups: exact MPS bond {psi.max_bond} (bound 64), {tm:.2f} s, mass {e.sum():.12f}; "
              f"Monte Carlo 10^6 paths: max |z| over counts with MC mass = {z.max():.2f}", flush=True)
        print(f"    conditioning would need 2^44 = {2**44:.2e} configurations", flush=True)
        for T in MATURITIES:
            el = tranche_el(count_dist(build(lam, region, sector, cell, THETA_TRUE, T)), n)
            eli = tranche_el(count_dist(build(lam, region, sector, cell, np.zeros(4), T)), n)
            print(f"    T={T:.0f}y expected tranche loss (% of tranche): " + "  ".join(f"{a*100:.0f}-{d*100:.0f}%: {x*100:6.3f}"
                  for (a, d), x in zip(TRANCHES, el)) + "   | independent: " + " ".join(f"{x*100:6.3f}" for x in eli), flush=True)
    if part in ("calibrate", "all"):
        quotes = {T: tranche_el(count_dist(build(lam, region, sector, cell, THETA_TRUE, T)), n) for T in MATURITIES}
        rng = np.random.default_rng(3)
        noisy = {T: q * np.exp(rng.normal(0, 0.01, len(q))) for T, q in quotes.items()}       # 1% quote noise
        cap = lam.min() * 0.999
        def obj(x):
            th = np.exp(x)
            if th.sum() >= cap: return 1e6
            err = 0.0
            for T in MATURITIES:
                el = tranche_el(count_dist(build(lam, region, sector, cell, th, T)), n)
                err += (np.log(el + 1e-12) - np.log(noisy[T] + 1e-12)) @ (np.log(el + 1e-12) - np.log(noisy[T] + 1e-12))
            return err
        x0 = np.log(np.full(4, 0.0005)); t0 = time.time(); evals = [0]
        def counted(x): evals[0] += 1; return obj(x)
        res = minimize(counted, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=600))
        th = np.exp(res.x)
        print(f"\ncalibration to 15 synthetic tranche quotes (5 tranches x 3, 5, 7 years; 1% noise): {evals[0]} exact "
              f"pricings, {time.time()-t0:.0f} s", flush=True)
        for name, a, b in zip(("market", "region", "sector", "cell"), THETA_TRUE, th):
            print(f"  {name:7s} true {a*1e4:6.2f} bp/yr   fitted {b*1e4:6.2f} bp/yr   rel. error {abs(b-a)/a:6.1%}", flush=True)
        print(f"  residual (sum of squared log errors) {res.fun:.2e}", flush=True)

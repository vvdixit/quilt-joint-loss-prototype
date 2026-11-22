"""
Paper I, Section 4.8: from an event set to the exact pool distribution, on the six-country Central Asian earthquake pool.

Run:  python3 -I event_set.py data/usgs/usgs_centralasia_M5_1973_2025.csv   (the catalogue is untrusted data)

Stochastic catalogue.  Epicentres and depths are resampled from the USGS ComCat catalogue (M >= 5, 1973-2025, 2,103
earthquakes) with Gaussian jitter (0.2 degrees, 5 km); magnitudes follow a Gutenberg-Richter law truncated at
M_max = 8.0, with the b-value fitted by Aki's estimator; the annual rate of M >= 5 events is the catalogue's.  Draws are
stored as uniforms, so a change of b or of the rate re-uses the same random numbers.  Payouts use the proxy trigger of
usgs_fit.py: shaking index S = M - a log10(max(R, 10 km)/10 km) at 37 exposure cities (a = 2), a country's step count
k = clip(floor((S_max - t1)/0.5) + 1, 0, 4) quarter steps of USD 17.5m, t1 set so that Kyrgyzstan and Tajikistan attach
in 3.9% of years in the historical record (the ADB bond's frequency).

Event-loss table: every simulated event that pays somewhere, with its vector of country steps.  Three pool models:
 A  exact event set: each distinct step vector is one Poisson jump on the capped joint-state lattice
 B  footprint grouping: one shock type per set of countries hit, each country with its own severity law within the
    group, independent across countries (the information Paper I's earlier model class could carry per shock)
 C  one severity law per country for all its events, own and shared (Paper I's model before Section 3's extension)
Targets over a three-year term: VaR and TVaR at 99.5%, each country's TVaR allocation, P(>= 2 countries exhausted).
Check of A: plain simulation of the event-loss table.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from usgs_fit import load, smax, steps, annual, COUNTRIES, CITIES, IDX, YEARS
from event_model import EventPool, plan_event
from complexity import tw_alloc
from hetero_benchmark import tail_measures
from sparse_event_set import exact_event_vectors

CITY = [(c, la, lo) for c in COUNTRIES for la, lo in CITIES[c]]
CLAT = np.radians([x[1] for x in CITY]); CLON = np.radians([x[2] for x in CITY]); CCTRY = np.array([IDX[x[0]] for x in CITY])
STEP, CAP, MMAX = 17.5, 4, 8.0

def shaking(lat, lon, dep, M, a=2.0):
    """[events x cities] shaking index, vectorised haversine."""
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    h = np.sin((CLAT - la) / 2) ** 2 + np.cos(la) * np.cos(CLAT) * np.sin((CLON - lo) / 2) ** 2
    R = np.hypot(6371.0 * 2 * np.arcsin(np.sqrt(h)), dep[:, None])
    return M[:, None] - a * np.log10(np.maximum(R, 10.0) / 10.0)

def country_steps(Scity, t1):
    Sc = np.full((Scity.shape[0], len(COUNTRIES)), -9.0)
    for c in range(len(COUNTRIES)): Sc[:, c] = Scity[:, CCTRY == c].max(1)
    return steps(Sc, t1)

def gr_mag(u, b, mc=5.0, mmax=MMAX):
    """inverse CDF of the Gutenberg-Richter law truncated to [mc, mmax]."""
    beta = b * math.log(10); return mc - np.log(1 - u * (1 - math.exp(-beta * (mmax - mc)))) / beta

class Catalogue:
    def __init__(self, ev, years=50000, seed=7):
        rng = np.random.default_rng(seed)
        lat = np.array([e[1] for e in ev]); lon = np.array([e[2] for e in ev]); dep = np.array([e[3] for e in ev]); M = np.array([e[4] for e in ev])
        self.rate = len(ev) / len(YEARS)                                        # M >= 5 events per year
        self.b = math.log10(math.e) / (M.mean() - (5.0 - 0.05))                 # Aki, 0.1 magnitude bins
        N = rng.poisson(self.rate * years); pick = rng.integers(0, len(ev), N)
        self.lat = lat[pick] + rng.normal(0, 0.2, N); self.lon = lon[pick] + rng.normal(0, 0.2, N)
        self.dep = np.maximum(dep[pick] + rng.normal(0, 5.0, N), 0.0); self.u = rng.random(N); self.years = years

    def elt(self, t1, b=None, a=2.0, rate_scale=1.0):
        """distinct country step vectors with annual rates."""
        M = gr_mag(self.u, self.b if b is None else b); idx = np.nonzero(M >= t1)[0]   # S <= M: smaller events cannot pay
        parts = []
        for s0 in range(0, idx.size, 200000):                                   # chunks keep the events x cities array small
            j = idx[s0:s0 + 200000]; K = country_steps(shaking(self.lat[j], self.lon[j], self.dep[j], M[j], a), t1)
            parts.append(K[K.sum(1) > 0])
        K = np.concatenate(parts) if parts else np.zeros((0, len(COUNTRIES)), int)
        vecs, counts = np.unique(K, axis=0, return_counts=True)
        return vecs, counts * rate_scale / self.years

def pools(vecs, rates, T=3.0):
    """EventPools A, B, C from an event-loss table of country step vectors."""
    n = vecs.shape[1]; caps = [CAP] * n
    own = np.zeros(n); own_law = np.zeros((n, CAP)); shA = []; groups = {}
    for v, r in zip(vecs, rates):
        S = tuple(np.nonzero(v)[0])
        if len(S) == 1:
            i = S[0]; own[i] += r; own_law[i, v[i] - 1] += r
        else:
            shA.append(dict(S=list(S), mu=r, sev={i: np.eye(CAP)[v[i] - 1] for i in S}))
            g = groups.setdefault(S, [0.0, np.zeros((n, CAP))]); g[0] += r
            for i in S: g[1][i, v[i] - 1] += r
    law = lambda w: w / w.sum() if w.sum() > 0 else np.eye(CAP)[0]
    sev_own = [law(own_law[i]) for i in range(n)]
    A = EventPool(caps, list(own), sev_own, shA, t=T)
    shB = [dict(S=list(S), mu=g[0], sev={i: law(g[1][i]) for i in S}) for S, g in groups.items()]
    B = EventPool(caps, list(own), sev_own, shB, t=T)
    tot = own_law.copy()                                                      # C: one law per country, all its events
    for S, g in groups.items():
        for i in S: tot[i] += g[1][i]
    C = EventPool(caps, list(own), [law(tot[i]) for i in range(n)], [dict(S=list(S), mu=g[0]) for S, g in groups.items()], t=T)
    return A, B, C

def summary(pool):
    t0 = time.process_time(); p, w, info = tw_alloc(pool, order="minfill", chunk=4); dt = time.process_time() - t0
    v, tv, A = tail_measures(p, w); return dict(v=v, tv=tv, A=A, p=p, time=dt, width=info["width"])

def p_exhausted(pool, k=2):
    """P(>= k countries exhausted): exhausted = loss units counted only at the cap (unit trick: unit 1 at cap only)."""
    n = pool.n; caps = pool.caps
    # distribution of the number exhausted = loss with u_i X_i replaced by 1{X_i = c_i}: use per-region indicator via units
    sub = EventPool(caps, pool.own, pool.sev, pool.shocks, t=pool.t)
    sub.factors_z = _indicator_factors(sub)
    p, _, _ = tw_alloc(sub, order="minfill", chunk=4)
    return float(p[k:].sum())

def _indicator_factors(pool):
    base = pool.factors_z
    def fz(ks, H):
        dom, F, reg = base(ks, H)
        for i, (fid, gw) in reg.items():
            c = pool.caps[i]; x = np.arange(c + 1); ind = (x == c).astype(float)
            zp = np.exp(2j * np.pi * np.outer(ind, ks) / H); F[fid] = (F[fid][0], zp, True); reg[i] = (fid, zp * ind[:, None])
        return dom, F, reg
    return fz

def simulate(vecs, rates, T, N, rng):
    """plain simulation of the event-loss table: Poisson count per distinct vector, capped sums."""
    X = np.zeros((N, vecs.shape[1]), int)
    for v, r in zip(vecs, rates):
        k = rng.poisson(r * T, N); nz = np.nonzero(k)[0]
        if nz.size: X[nz] += k[nz, None] * v
    return np.minimum(X, CAP)

if __name__ == "__main__":
    ev = [e for e in load(sys.argv[1])]
    S_hist = smax(ev); t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(S_hist, t))[:, [3, 4]].astype(bool).mean() - 0.039))
    cat = Catalogue(ev)
    print(f"catalogue: {len(ev)} earthquakes, {cat.rate:.1f} M>=5 events a year, Gutenberg-Richter b = {cat.b:.2f}, M_max {MMAX}; "
          f"stochastic catalogue {cat.years} years, {cat.u.size} events; proxy trigger t1 = {t1:.2f}", flush=True)
    vecs, rates = cat.elt(t1)
    multi = (vecs > 0).sum(1) > 1
    print(f"event-loss table: {rates.sum():.3f} paying events a year in {len(vecs)} distinct step vectors; "
          f"multi-country events {rates[multi].sum():.4f} a year ({multi.sum()} vectors, {len(set(tuple(np.nonzero(v)[0]) for v in vecs[multi]))} footprints)", flush=True)
    per = (vecs > 0) * rates[:, None]; print("annual paying-event rate by country: " + ", ".join(f"{c[:3]} {x:.3f}" for c, x in zip(COUNTRIES, per.sum(0))), flush=True)
    A, B, C = pools(vecs, rates)
    res = {}
    for name, P in (("A exact event set", A), ("B footprint groups", B), ("C one law per country", C)):
        if name.startswith("A"):
            sparse = exact_event_vectors(vecs, rates, [CAP] * len(COUNTRIES), term=3.0)
            r = dict(v=sparse["var"], tv=sparse["tv"], A=sparse["alloc"], p=sparse["p"],
                     p2=sparse["p2"], time=sparse["elapsed"], states=sparse["states"])
            method = f"sparse {r['states']:,}-state generator, {r['time']:.2f} s"
        else:
            r = summary(P); r["p2"] = p_exhausted(P, 2)
            method = f"width {r['width']:.1f} bits, {r['time']:.2f} s"
        res[name[0]] = r
        print(f"  {name:24s}: {len(P.shocks):4d} shock types, {method} | VaR {r['v'] * STEP:.0f}m, TVaR "
              f"{r['tv'] * STEP:.1f}m, P(>=2 exhausted) {r['p2']:.2e} | allocations " + ", ".join(f"{c[:3]} {a * STEP:.1f}" for c, a in zip(COUNTRIES, r["A"])), flush=True)
    for k in ("B", "C"):
        dA = (res[k]["A"] - res["A"]["A"]) / res["A"]["A"]
        print(f"  error of {k} against A: TVaR {res[k]['tv'] / res['A']['tv'] - 1:+.1%}, P(>=2 exhausted) {res[k]['p2'] / res['A']['p2'] - 1:+.1%}, "
              f"allocations {dA.min():+.1%} to {dA.max():+.1%}", flush=True)
    rng = np.random.default_rng(3); N = 2_000_000; t0 = time.process_time(); X = simulate(vecs, rates, 3.0, N, rng); L = X.sum(1)
    tv_mc = tail_measures(np.bincount(L, minlength=4 * 6 + 1) / N)[1]; p2_mc = ((X == CAP).sum(1) >= 2).mean()
    print(f"  check, plain simulation of the event-loss table ({N:,} terms, {time.process_time() - t0:.1f} s): TVaR {tv_mc * STEP:.1f}m "
          f"(exact A {res['A']['tv'] * STEP:.1f}m), P(>=2 exhausted) {p2_mc:.2e} +- {math.sqrt(p2_mc * (1 - p2_mc) / N):.1e} (exact A {res['A']['p2']:.2e})", flush=True)

"""
A real pool large enough to need the method (15 Nov 2026): India's 36 states and union territories as an earthquake
pool, from an event set built like event_set.py's Central Asian one.

Run: .venv/bin/python3 -I india_event_set.py data/india/geoBoundaries-IND-ADM1_simplified.geojson data/usgs/usgs_india_M5_1973_2025.csv
(both files are downloaded data; -I keeps the script directory off sys.path except as added below)

Exposure: a 0.5-degree grid of points inside each unit (point in polygon) plus its centroid, so small units have at
least one point.  Shaking index at a point S = M - 2 log10(max(R, 10 km)/10 km) (as usgs_fit.py); a unit's index is the
maximum over its points; an event pays k = clip(floor((S - t1)/0.5) + 1, 0, 4) quarter steps of USD 17.5m.  One trigger
t1 for all units, set so that the five most frequently paying units pay in a mean 3.9% of historical years (the ADB
bond's attachment frequency).  Catalogue: USGS ComCat, 6-38N 68-98E, M >= 5, 1973-2025 (events outside India shake
Indian units).  Stochastic catalogue: epicentres resampled with jitter (0.2 deg, 5 km), Gutenberg-Richter magnitudes
(Aki b, M_max 8.5), 50,000 years, seed 7.  Event-loss table: each distinct 36-vector of unit steps is one shock type with
point-mass severities (Paper I Section 3.5).  Targets over three years: VaR/TVaR 99.5%, every unit's TVaR allocation.
"""
import sys, os, json, csv, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

STEP, CAP, MMAX, YEARS0, YEARS1 = 17.5, 4, 8.5, 1973, 2025

def rings(g):
    if g["type"] == "Polygon": return [g["coordinates"]]
    return g["coordinates"]

def inside(px, py, poly):
    """even-odd rule over all rings of a polygon list (outer + holes), vectorised over points."""
    res = np.zeros(px.shape, bool)
    for ring in poly:
        r = np.asarray(ring, float); x0, y0 = r[:-1, 0], r[:-1, 1]; x1, y1 = r[1:, 0], r[1:, 1]
        for a, b, c, d in zip(x0, y0, x1, y1):
            cond = ((b > py) != (d > py))
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = a + (py - b) * (c - a) / (d - b)
            res ^= cond & (px < xi)
    return res

def exposure(path, step=0.5):
    d = json.load(open(path)); names, pts = [], []
    for f in d["features"]:
        names.append(str(f["properties"].get("shapeName", "?"))); polys = rings(f["geometry"])
        allxy = np.concatenate([np.asarray(p[0], float) for p in polys]); x0, y0 = allxy.min(0); x1, y1 = allxy.max(0)
        gx, gy = np.meshgrid(np.arange(math.floor(x0 / step) * step, x1 + step, step), np.arange(math.floor(y0 / step) * step, y1 + step, step))
        gx, gy = gx.ravel(), gy.ravel(); m = np.zeros(gx.shape, bool)
        for p in polys: m |= inside(gx, gy, p)
        P = list(zip(gy[m], gx[m])); cy, cx = allxy[:, 1].mean(), allxy[:, 0].mean()
        pts.append(P + [(cy, cx)])
    return names, pts

def load_catalogue(path):
    ev = []
    for r in csv.DictReader(open(path)):
        if r.get("type", "earthquake") != "earthquake": continue
        try: ev.append((int(r["time"][:4]), float(r["latitude"]), float(r["longitude"]), float(r["depth"] or 10), float(r["mag"])))
        except ValueError: continue
    return [e for e in ev if YEARS0 <= e[0] <= YEARS1 and e[4] >= 5.0]

class Shaker:
    def __init__(self, pts):
        self.unit = np.concatenate([[i] * len(p) for i, p in enumerate(pts)]); P = np.array([q for p in pts for q in p])
        self.lat = np.radians(P[:, 0]); self.lon = np.radians(P[:, 1]); self.n = len(pts)
    def unit_index(self, lat, lon, dep, M, a=2.0, chunk=4000):
        out = np.full((len(M), self.n), -9.0)
        for s in range(0, len(M), chunk):
            la = np.radians(lat[s:s + chunk])[:, None]; lo = np.radians(lon[s:s + chunk])[:, None]
            h = np.sin((self.lat - la) / 2) ** 2 + np.cos(la) * np.cos(self.lat) * np.sin((self.lon - lo) / 2) ** 2
            R = np.hypot(6371.0 * 2 * np.arcsin(np.sqrt(h)), dep[s:s + chunk, None])
            S = M[s:s + chunk, None] - a * np.log10(np.maximum(R, 10.0) / 10.0)
            for i in range(self.n): out[s:s + chunk, i] = S[:, self.unit == i].max(1)
        return out

def steps(S, t1): return np.clip(np.floor((S - t1) / 0.5).astype(int) + 1, 0, CAP)

def gr_mag(u, b, mc=5.0, mmax=MMAX):
    beta = b * math.log(10); return mc - np.log(1 - u * (1 - math.exp(-beta * (mmax - mc)))) / beta

if __name__ == "__main__":
    t0 = time.time()
    names, pts = exposure(sys.argv[1]); sh = Shaker(pts); n = len(names)
    ev = load_catalogue(sys.argv[2]); yrs = np.array([e[0] for e in ev]); lat, lon, dep, M = (np.array([e[k] for e in ev]) for k in (1, 2, 3, 4))
    print(f"{n} units, {sum(len(p) for p in pts)} exposure points ({min(len(p) for p in pts)}-{max(len(p) for p in pts)} per unit); "
          f"catalogue {len(ev)} earthquakes M>=5 {YEARS0}-{YEARS1}", flush=True)
    Sh = sh.unit_index(lat, lon, dep, M); Y = YEARS1 - YEARS0 + 1
    def hist_freq(t1):
        K = steps(Sh, t1); att = np.zeros((Y, n), bool)
        for y, k in zip(yrs - YEARS0, K): att[y] |= k > 0
        return att.mean(0)
    grid = np.arange(4.0, 8.01, 0.05)
    t1 = min(grid, key=lambda t: abs(np.sort(hist_freq(t))[-5:].mean() - 0.039))
    if len(sys.argv) > 3: t1 = float(sys.argv[3])                      # trigger override (sensitivity)
    f = hist_freq(t1)
    top = np.argsort(-f)[:8]
    print(f"proxy trigger t1 = {t1:.2f}: historical attachment frequency, top units: " + ", ".join(f"{names[i]} {f[i]:.1%}" for i in top)
          + f"; units with any historical payout: {(f > 0).sum()}", flush=True)
    rng = np.random.default_rng(7); rate = len(ev) / Y; b = math.log10(math.e) / (M.mean() - (5.0 - 0.05)); years = 50000
    N = rng.poisson(rate * years); pick = rng.integers(0, len(ev), N)
    slat = lat[pick] + rng.normal(0, 0.2, N); slon = lon[pick] + rng.normal(0, 0.2, N); sdep = np.maximum(dep[pick] + rng.normal(0, 5.0, N), 0.0)
    sM = gr_mag(rng.random(N), b); keep = np.nonzero(sM >= t1)[0]
    print(f"stochastic catalogue: {years} years, {N:,} events (rate {rate:.1f}/yr, b = {b:.2f}, M_max {MMAX}); {keep.size:,} with M >= t1", flush=True)
    K = steps(sh.unit_index(slat[keep], slon[keep], sdep[keep], sM[keep]), t1); K = K[K.sum(1) > 0]
    vecs, counts = np.unique(K, axis=0, return_counts=True); rates = counts / years
    multi = (vecs > 0).sum(1) > 1; fp = {tuple(np.nonzero(v)[0]) for v in vecs}
    print(f"event-loss table: {rates.sum():.3f} paying events/yr, {len(vecs)} distinct vectors ({multi.sum()} multi-unit, rate {rates[multi].sum():.4f}/yr), "
          f"{len(fp)} footprints, largest footprint {max(len(x) for x in fp)} units; units ever paying {(vecs.sum(0) > 0).sum()}", flush=True)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "india_elt.npz" if len(sys.argv) <= 3 else f"india_elt_t{t1:.2f}.npz"), vecs=vecs, rates=rates, names=np.array(names), t1=t1)
    print(f"saved ({time.time() - t0:.0f} s)")

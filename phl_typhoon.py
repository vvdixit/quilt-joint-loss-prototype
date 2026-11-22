"""
A real parametric pool (15 Nov 2026): the Philippines Parametric Catastrophe Risk Insurance Program (GSIS / World Bank,
2017-19): 25 provinces, typhoon cover, payouts from a modelled-loss index with two trigger points per province, a
medium event (10% annual probability) and a severe one (3.3%), annual term (programme FAQ, financialprotectionforum.org).
The programme's AIR loss model is not public; this script builds a proxy index from IBTrACS tracks.

Run: .venv/bin/python3 -I phl_typhoon.py data/philippines/geoBoundaries-PHL-ADM2_simplified.geojson data/ibtracs/ibtracs.WP.list.v04r01.csv [all]
     ('all' = all 87 units; default = the programme's 25 provinces).  Data files are untrusted downloads.

Hazard: IBTrACS WP 1980-2024, main tracks, USA_WIND (1-min, kt) and USA_RMW (nmi; 30 nmi when missing), interpolated to
1-hour steps.  Wind at a point: V = Vmax for r <= Rmax, Vmax (Rmax/r)^0.6 beyond (a simplified Holland/Rankine profile, no
asymmetry or land decay).  Exposure: a 0.15-degree grid inside each unit plus its centroid, at most 15 points.
Stochastic set: B = 400 perturbed copies of the 45 historical seasons (each storm's track shifted by N(0, 0.5 deg) in
latitude and longitude, intensity scaled by exp(N(0, 0.1))): 18,000 years.  Index of unit i for a storm = the largest wind
at its points.  Triggers per unit: t1_i, t2_i = the winds with annual exceedance probability 10% and 3.3% in the
stochastic set; a storm pays 1 step at >= t1_i and 2 steps at >= t2_i, annual cap 2 steps of USD 10m per unit.
Output: event-loss table (distinct unit step vectors, annual rates) -> phl_elt[_all].npz.
"""
import sys, os, json, csv, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from india_event_set import rings, inside

PROGRAM = ["Albay", "Aurora", "Batanes", "Cagayan", "Camarines Norte", "Camarines Sur", "Catanduanes", "Cebu", "Davao del Sur",
           "Davao Oriental", "Dinagat Islands", "Eastern Samar", "Ilocos Norte", "Ilocos Sur", "Isabela", "Laguna", "Leyte",
           "Northern Samar", "Pampanga", "Quezon", "Rizal", "Sorsogon", "Surigao del Norte", "Surigao del Sur", "Zambales"]
Y0, Y1, CAPS = 1980, 2024, 2
B = int(next((a[2:] for a in sys.argv if a.startswith('B=')), 400))

def exposure(path, units, step=0.15, cap=15, seed=1):
    d = json.load(open(path)); rng = np.random.default_rng(seed); out = {}
    for f in d["features"]:
        nm = str(f["properties"].get("shapeName", "?"))
        if units is not None and nm not in units: continue
        polys = rings(f["geometry"]); allxy = np.concatenate([np.asarray(p[0], float) for p in polys])
        x0, y0 = allxy.min(0); x1, y1 = allxy.max(0)
        gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)); gx, gy = gx.ravel(), gy.ravel()
        m = np.zeros(gx.shape, bool)
        for p in polys: m |= inside(gx, gy, p)
        P = np.c_[gy[m], gx[m]]
        if len(P) > cap - 1: P = P[rng.choice(len(P), cap - 1, replace=False)]
        out[nm] = np.vstack([P, [allxy[:, 1].mean(), allxy[:, 0].mean()]])
    return out

def tracks(path):
    S = {}
    with open(path) as fh:
        rd = csv.reader(fh); hdr = next(rd); next(rd); ix = {h: k for k, h in enumerate(hdr)}
        for r in rd:
            try: yr = int(r[ix["SEASON"]])
            except ValueError: continue
            if yr < Y0 or yr > Y1 or r[ix["TRACK_TYPE"]] != "main": continue
            w = r[ix["USA_WIND"]].strip()
            if not w: continue
            lat, lon = float(r[ix["USA_LAT"]] or r[ix["LAT"]]), float(r[ix["USA_LON"]] or r[ix["LON"]])
            rm = r[ix["USA_RMW"]].strip(); rm = float(rm) if rm else 30.0
            S.setdefault(r[ix["SID"]], [yr, []])[1].append((lat, lon, float(w), rm))
    out = []
    for sid, (yr, pts) in S.items():
        a = np.array(pts)
        if len(a) < 2: continue
        if not ((a[:, 0] > 0) & (a[:, 0] < 25) & (a[:, 1] > 110) & (a[:, 1] < 135)).any(): continue
        t = np.arange(len(a)); tt = np.linspace(0, len(a) - 1, 6 * (len(a) - 1) + 1)   # 6-hourly -> hourly
        h = np.c_[[np.interp(tt, t, a[:, k]) for k in range(4)]].T
        near = (h[:, 0] > -1) & (h[:, 0] < 26) & (h[:, 1] > 112) & (h[:, 1] < 131)      # within ~6 deg of the islands
        if near.any(): out.append((yr, h[near].astype(np.float32)))
    return out

def max_wind(trk, P, dlat=0.0, dlon=0.0, scale=1.0):
    la = np.radians(trk[:, 0] + dlat)[:, None]; lo = np.radians(trk[:, 1] + dlon)[:, None]
    pl, pn = np.radians(P[:, 0])[None, :], np.radians(P[:, 1])[None, :]
    h = np.sin((pl - la) / 2) ** 2 + np.cos(la) * np.cos(pl) * np.sin((pn - lo) / 2) ** 2
    r = 6371.0 * 2 * np.arcsin(np.sqrt(h)) / 1.852                                        # nmi
    V = scale * trk[:, 2:3]; Rm = trk[:, 3:4]
    W = np.where(r <= Rm, V, V * (Rm / np.maximum(r, 1e-6)) ** 0.6)
    return W.max(0)

if __name__ == "__main__":
    t0 = time.time(); ALL = "all" in sys.argv
    ex = exposure(sys.argv[1], None if ALL else set(PROGRAM)); names = sorted(ex); n = len(names)
    assert ALL or n == 25, (n, sorted(set(PROGRAM) - set(names)))
    P = np.vstack([ex[k] for k in names]); unit = np.concatenate([[i] * len(ex[k]) for i, k in enumerate(names)])
    trk = tracks(sys.argv[2]); years = Y1 - Y0 + 1
    print(f"{n} units, {len(P)} exposure points; {len(trk)} IBTrACS storms {Y0}-{Y1} passing 0-25N 110-135E", flush=True)
    order = np.argsort(unit, kind='stable'); starts = np.r_[0, np.cumsum(np.bincount(unit))[:-1]]
    rng = np.random.default_rng(7); idx = np.zeros((B * len(trk), n), np.float32); yr = np.zeros(B * len(trk), np.int32); k = 0
    for b in range(B):
        for y, a in trk:
            dl, dn, sc = (0.0, 0.0, 1.0) if b == 0 else (rng.normal(0, 0.5), rng.normal(0, 0.5), math.exp(rng.normal(0, 0.1)))
            w = max_wind(a, P, dl, dn, sc); idx[k] = np.maximum.reduceat(w[order], starts); yr[k] = b * years + (y - Y0); k += 1
        if b % 50 == 0: print(f"  replicate {b}: {time.time() - t0:.0f} s", flush=True)
    Yall = B * years; ann = np.zeros((Yall, n), np.float32)
    np.maximum.at(ann, yr, idx)
    t1 = np.quantile(ann, 0.90, axis=0); t2 = np.quantile(ann, 1 - 1 / 30, axis=0)
    K = (idx >= t1).astype(int) + (idx >= t2).astype(int); keep = K.sum(1) > 0
    vecs, counts = np.unique(K[keep], axis=0, return_counts=True); rates = counts / Yall
    sz = (vecs > 0).sum(1); fp = {tuple(np.nonzero(v)[0]) for v in vecs}
    hist = ann[:years]; f1 = (hist >= t1).mean(0)
    print(f"triggers (kt): 1-in-10 median {np.median(t1):.0f} [{t1.min():.0f}, {t1.max():.0f}], 1-in-30 median {np.median(t2):.0f}; "
          f"historical attachment 1980-2024: median {np.median(f1):.1%}", flush=True)
    print(f"event-loss table: {rates.sum():.3f} paying storms/yr, {len(vecs)} vectors ({(sz > 1).sum()} multi-unit), {len(fp)} footprints, "
          f"footprint size median {int(np.median(sz))}, 90th pct {int(np.quantile(sz, 0.9))}, max {sz.max()}; ({time.time() - t0:.0f} s)", flush=True)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "phl_elt_all.npz" if ALL else "phl_elt.npz"), vecs=vecs, rates=rates, names=np.array(names), t1=t1, t2=t2)

"""
A coastal-county hurricane pool (15 Nov 2026): US Gulf and Atlantic coastal counties, parametric wind cover per county.
Run: .venv/bin/python3 -I us_hurricane.py data/census/2024_Gaz_counties_national.zip data/noaa/hurdat2-1851-2025-02272026.txt [B=..]

Counties: in the 18 Gulf/Atlantic states from Texas to Maine, with water area >= 40 sq mi (coastal counties carry their
coastal waters) and centroid east of 98W and south of 45.5N (a proxy for the NOAA coastal-county list, which we did not
download); one exposure point per county (Census internal point).  Hazard: HURDAT2 1950-2025, 6-hourly -> hourly,
Vmax (kt); radius of maximum wind from HURDAT2 where given (2021+), else 25 nmi; wind at a point Vmax for r <= Rmax,
Vmax (Rmax/r)^0.6 beyond.  Stochastic set: B perturbed copies of the 76 historical seasons (track shift N(0, 0.4 deg),
intensity x exp(N(0, 0.1))).  Triggers per county: winds with annual exceedance 4% (1-in-25, the ADB bond's frequency) and
1% (1-in-100); a storm pays 1 step at >= t1_i, 2 steps at >= t2_i; annual cap 2 steps of USD 10m.  -> us_elt.npz.
"""
import sys, os, io, zipfile, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from phl_typhoon import max_wind
STATES = {"TX", "LA", "MS", "AL", "FL", "GA", "SC", "NC", "VA", "MD", "DE", "NJ", "NY", "CT", "RI", "MA", "NH", "ME"}
Y0, Y1 = 1950, 2025
B = int(next((a[2:] for a in sys.argv if a.startswith("B=")), 400))

def counties(path):
    z = zipfile.ZipFile(path); txt = z.read(z.namelist()[0]).decode("latin1").splitlines(); hdr = [h.strip() for h in txt[0].split("\t")]
    ix = {h: k for k, h in enumerate(hdr)}; out = []
    for line in txt[1:]:
        r = [x.strip() for x in line.split("\t")]
        if r[ix["USPS"]] not in STATES: continue
        lat, lon, aw = float(r[ix["INTPTLAT"]]), float(r[ix["INTPTLONG"]]), float(r[ix["AWATER_SQMI"]])
        if aw >= 40 and lon > -98 and lat < 45.5: out.append((r[ix["USPS"]] + " " + r[ix["NAME"]], lat, lon))
    return out

def hurdat(path):
    out, cur = [], None
    for line in open(path):
        f = [x.strip() for x in line.split(",")]
        if f[0].startswith("AL") and len(f) >= 3 and not f[0][2:].isdigit() is False and len(f[0]) == 8:
            cur = [int(f[0][4:8]), []]; out.append(cur); continue
        if cur is None or len(f) < 8: continue
        lat = float(f[4][:-1]) * (1 if f[4][-1] == "N" else -1); lon = float(f[5][:-1]) * (-1 if f[5][-1] == "W" else 1)
        v = float(f[6]); rm = float(f[20]) if len(f) > 20 and f[20] not in ("", "-999") else 25.0
        if v > 0: cur[1].append((lat, lon, v, rm))
    res = []
    for yr, pts in out:
        if yr < Y0 or yr > Y1 or len(pts) < 2: continue
        a = np.array(pts); t = np.arange(len(a)); tt = np.linspace(0, len(a) - 1, 6 * (len(a) - 1) + 1)
        h = np.c_[[np.interp(tt, t, a[:, k]) for k in range(4)]].T
        near = (h[:, 0] > 22) & (h[:, 0] < 47) & (h[:, 1] > -100) & (h[:, 1] < -64)
        if near.any(): res.append((yr, h[near].astype(np.float32)))
    return res

if __name__ == "__main__":
    t0 = time.time(); C = counties(sys.argv[1]); names = [c[0] for c in C]; P = np.array([[c[1], c[2]] for c in C]); n = len(C)
    trk = hurdat(sys.argv[2]); years = Y1 - Y0 + 1
    print(f"{n} coastal counties (proxy); {len(trk)} HURDAT2 storms {Y0}-{Y1} near the coast", flush=True)
    rng = np.random.default_rng(7); idx = np.zeros((B * len(trk), n), np.float32); yr = np.zeros(B * len(trk), np.int32); k = 0
    for b in range(B):
        for y, a in trk:
            dl, dn, sc = (0.0, 0.0, 1.0) if b == 0 else (rng.normal(0, 0.4), rng.normal(0, 0.4), math.exp(rng.normal(0, 0.1)))
            idx[k] = max_wind(a, P, dl, dn, sc); yr[k] = b * years + (y - Y0); k += 1
        if b % 50 == 0: print(f"  replicate {b}: {time.time() - t0:.0f} s", flush=True)
    Yall = B * years; ann = np.zeros((Yall, n), np.float32); np.maximum.at(ann, yr, idx)
    t1 = np.quantile(ann, 0.96, axis=0); t2 = np.quantile(ann, 0.99, axis=0)
    K = (idx >= t1).astype(int) + (idx >= t2).astype(int); keep = K.sum(1) > 0
    vecs, counts = np.unique(K[keep], axis=0, return_counts=True); rates = counts / Yall; sz = (vecs > 0).sum(1)
    print(f"triggers (kt): 1-in-25 median {np.median(t1):.0f} [{t1.min():.0f}, {t1.max():.0f}], 1-in-100 median {np.median(t2):.0f}; "
          f"event-loss table: {rates.sum():.3f} paying storms/yr, {len(vecs)} vectors ({(sz > 1).sum()} multi-unit), footprint size median "
          f"{int(np.median(sz))}, 90th pct {int(np.quantile(sz, 0.9))}, max {sz.max()} ({time.time() - t0:.0f} s)", flush=True)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "us_elt.npz" if B > 3 else "us_elt_b3.npz"), vecs=vecs, rates=rates, names=np.array(names), t1=t1, t2=t2)

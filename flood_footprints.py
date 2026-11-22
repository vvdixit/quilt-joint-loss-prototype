"""India district flood footprints from the DFO Global Active Archive (ArcGIS copy, data/floods/dfo_india.geojson):
for every event, the districts (geoBoundaries IND ADM2, centroid in the event polygon) it covers. Run with python3 -I."""
import sys, os, json, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from india_event_set import rings, inside
D = json.load(open(sys.argv[1])); E = json.load(open(sys.argv[2]))
cent = []
for f in D["features"]:
    xy = np.concatenate([np.asarray(p[0], float) for p in rings(f["geometry"])]); cent.append(xy.mean(0))
cent = np.array(cent); cx, cy = cent[:, 0], cent[:, 1]
sizes, yrs = [], []
for f in E["features"]:
    m = np.zeros(len(cent), bool)
    for p in rings(f["geometry"]): m |= inside(cx, cy, p)
    sizes.append(int(m.sum())); yrs.append(datetime.datetime.fromtimestamp(f["properties"]["BEGAN"] / 1000, datetime.timezone.utc).year)
s = np.array(sizes); y = np.array(yrs)
print(f"{len(cent)} districts; {len(s)} flood events {y.min()}-{y.max()} ({len(set(y))} years); districts per event: median {np.median(s):.0f}, "
      f"10% {np.quantile(s, .1):.0f}, 90% {np.quantile(s, .9):.0f}, max {s.max()}; events with <= 3 districts: {(s <= 3).mean():.0%}, with 0: {(s == 0).sum()}")

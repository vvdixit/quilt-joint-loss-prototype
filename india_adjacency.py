"""
India state / union-territory adjacency from geoBoundaries IND ADM1 (simplified GeoJSON; source DataMeet India and the
Election Commission of India, CC BY 2.5 IN).  Two units border each other when their boundaries share a segment:
the simplified geometries are built with topology-preserving simplification, so a shared border keeps identical
vertices on both sides.  Vertices are rounded to 1e-6 degrees.  Run with python3 -I (the file is downloaded data).
Usage: python3 -I india_adjacency.py data/india/geoBoundaries-IND-ADM1_simplified.geojson > india_adjacency.txt
"""
import json, sys, itertools, collections

def rings(geom):
    if geom["type"] == "Polygon": return geom["coordinates"]
    if geom["type"] == "MultiPolygon": return [r for poly in geom["coordinates"] for r in poly]
    raise ValueError(geom["type"])

def load(path):
    d = json.load(open(path))
    units = []
    for f in d["features"]:
        name = str(f["properties"].get("shapeName", "?"))
        segs = set()
        for r in rings(f["geometry"]):
            pts = [(round(x, 6), round(y, 6)) for x, y in r]
            for a, b in zip(pts, pts[1:]):
                if a != b: segs.add((a, b) if a < b else (b, a))
        units.append((name, segs))
    return units

def adjacency(units, min_shared=1):
    owner = collections.defaultdict(set)
    for k, (_, segs) in enumerate(units):
        for s in segs: owner[s].add(k)
    shared = collections.Counter()
    for s, ks in owner.items():
        for a, b in itertools.combinations(sorted(ks), 2): shared[(a, b)] += 1
    return {e: c for e, c in shared.items() if c >= min_shared}

if __name__ == "__main__":
    units = load(sys.argv[1]); adj = adjacency(units)
    names = [u[0] for u in units]
    print(f"{len(units)} units; {len(adj)} bordering pairs (shared boundary segments >= 1)")
    deg = collections.Counter()
    for a, b in adj: deg[a] += 1; deg[b] += 1
    for k in sorted(range(len(units)), key=lambda k: names[k]):
        nb = sorted(names[b if a == k else a] for (a, b) in adj if k in (a, b))
        print(f"  {names[k]:45s} {deg[k]:2d}: {', '.join(nb)}")
    print("PAIRS")
    for (a, b), c in sorted(adj.items(), key=lambda t: (names[t[0][0]], names[t[0][1]])):
        print(f"{names[a]}|{names[b]}|{c}")

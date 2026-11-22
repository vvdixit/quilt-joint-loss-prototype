"""
Annex A16 tallies over the 18 distinct cells: with two countries the regional and every-pair pools are the same pool, so the
'all-pairs 2' rows of qae_scaling_per_query.txt and cmc_scaling.txt are dropped.  Verdicts as printed in those files.
Run: python3 a16_tally.py > a16_tally.txt
"""
import re
def tally(fname, cols):
    t = {e: {"WIN": 0, "tie": 0, "LOSS": 0} for e in ("MLAE", "IQAE")}
    for l in open(fname):
        if not re.match(r"^(regional|all-pairs)", l) or l.startswith("all-pairs   2 "): continue
        v = re.findall(r"\b(WIN|tie|LOSS)\b", l)
        t["MLAE"][v[cols[0]]] += 1; t["IQAE"][v[cols[1]]] += 1
    return t
print("A16, 18 distinct cells")
print("  against tilted event simulation (qae_scaling_per_query.txt):", tally("qae_scaling_per_query.txt", (0, 1)))
print("  against the best of tilted simulation and conditional Monte Carlo (cmc_scaling.txt):", tally("cmc_scaling.txt", (0, 1)))

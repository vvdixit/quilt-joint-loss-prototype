"""Time of the brief's importance sampler to bring all five ADB targets to 1% relative RMSE (for proposal Figure 6).
Paths needed per target = 65,536 * (RMSE at 65,536 / 1%)^2, RMSEs from brief_samplers.txt (importance row);
time per path measured here on one core (best of 3 runs of 2^20 paths)."""
import time, numpy as np, warnings
warnings.filterwarnings("ignore")
from adb_model import *
sc = SCENARIOS["adb-base"]
import re
_rows = [l for l in open("brief_samplers.txt") if l.startswith("importance")]
_v = [float(x) for x in re.findall(r"([0-9.]+)%", _rows[2])]  # third importance row = 65,536 paths
rm = dict(zip(["E[L]", "P(both pay)", "P(L>80m)", "E[(L-80m)+]", "P(both exhausted)"], _v))  # % at 65,536 paths
need = {k: 65536 * (v / 1.0) ** 2 for k, v in rm.items()}
N = 2 ** 20; best = 1e9
for r in range(3):
    s = PathSampler(sc, seed=r); t = time.perf_counter(); s.importance(N); best = min(best, time.perf_counter() - t)
per = best / N
for k, v in need.items(): print(f"{k:20s} paths for 1%: {v:9.3g}  time {v * per:7.2f} s")
print(f"time per path {per * 1e6:.3f} us; all five targets to 1% (one run of {max(need.values()):.3g} paths): {max(need.values()) * per:.1f} s")

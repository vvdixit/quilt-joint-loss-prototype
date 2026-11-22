"""The brief's four samplers on the ADB bond at 4,096 / 16,384 / 65,536 paths (proposal Table 1),
500 repeats (seeds 10,000 + r, as in quantum_per_query25.py), relative RMSE against the exact values. Compare with quantum_per_query.txt and quantum_per_query25.txt (QAE at the same
numbers of queries; a query = one call of the payout oracle, so a circuit with k Grover repetitions costs 2k + 1)."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from adb_model import *
sc = SCENARIOS["adb-base"]
exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
R = 500
print("exact: " + ", ".join(f"{t} {v:.6g}" for t, v in zip(TARGET_NAMES, exact)))
for N in (2**12, 2**14, 2**16):
    print(f"\nBudget N={N:,} paths, {R} repeats: relative RMSE vs exact")
    print(f"{'method':18s}" + "".join(f"{t:>20s}" for t in TARGET_NAMES))
    for name in ("monte_carlo", "sobol", "stratified", "importance"):
        ests = []
        for r in range(R):
            s = PathSampler(sc, seed=10_000 + r); e = getattr(s, name)(N)
            ests.append(e[0] if name == "sobol" else e)
        ests = np.array(ests); rmse = np.sqrt(((ests - exact) ** 2).mean(0)) / exact
        print(f"{name:18s}" + "".join(f"{v:20.1%}" for v in rmse), flush=True)

import numpy as np, warnings
warnings.filterwarnings("ignore")
from adb_model import *
sc = SCENARIOS["adb-base"]
exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
R = 30
for N in (2**14, 2**17):
    print(f"\nBudget N={N:,} paths, {R} repeats — relative RMSE vs exact (lower = better)")
    print(f"{'method':18s}" + "".join(f"{t:>20s}" for t in TARGET_NAMES))
    for name in ("monte_carlo","sobol","stratified","importance"):
        ests=[]
        for r in range(R):
            s=PathSampler(sc, seed=r); e=getattr(s,name)(N)
            ests.append(e[0] if name=="sobol" else e)
        ests=np.array(ests); rmse=np.sqrt(((ests-exact)**2).mean(0))/exact
        print(f"{name:18s}"+"".join(f"{v:20.1%}" for v in rmse))

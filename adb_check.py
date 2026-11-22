"""Section 4.1: the 25 ADB reference values (five targets x five scenarios) against the exact model, with timing."""
import time
import numpy as np
from adb_model import SCENARIOS, REFERENCE, term_distribution, annual_state_distribution, targets_from_distribution
for name, sc in SCENARIOS.items():
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); est = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc); ts.append(time.perf_counter() - t0)
    ref = np.array(REFERENCE[name]); rel = est / ref - 1
    print(f"{name:18s} {min(ts) * 1e3:6.1f} ms (best of 5)  " + "  ".join(f"{e:.5g}/{r:.5g} ({x:+.1e})" for e, r, x in zip(est, ref, rel)))

"""
Replays quantum_is25.py with the samplers stubbed (they do not use the shared random stream), so every quantum number is
identical, and prints the 95% bootstrap interval of importance-sampled MLAE that quantum_is25.txt omits (lines MLCI).
Run: PYTHONPATH=. python3 quantum_is25_mlae_ci.py | grep MLCI | sed 's/ || .*//' > quantum_is25_mlae_ci.txt
"""
import numpy as np
exec(open("quantum_iqae25.py").read().split('print(f"R = {R} repeats each')[0])
src = open("quantum_is25.py").read()
src = src.replace('src = open("quantum_iqae25.py").read(); exec(src.split(\'print(f"R = \')[0])', "")
head, body = src.split('print(f"R = {R}; RMSE', 1)
exec(head)
def samplers(sc, ex, B): return {nm: np.zeros((R, 5)) for nm in ("monte_carlo", "sobol", "stratified", "importance")}
body = 'print(f"R = {R}; RMSE' + body
body = body.replace('print(f"  {name:17s} {B:6d} {TARGET_NAMES[n]:19s} a {amp[n]:.2e}', 'print(f"MLCI {name} {B} {TARGET_NAMES[n]} | {rm[0]:.2f} [{rm[1]:.2f},{rm[2]:.2f}] | IQAE {ri[0]:.2f} || {name:17s} {B:6d} {TARGET_NAMES[n]:19s} a {amp[n]:.2e}')
assert "MLCI" in body
exec(body)

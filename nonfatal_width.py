"""Width cost (review 3, 7 Nov 2026) of the Poisson-marking reduction of non-fatal shocks (complexity.mark_nonfatal).
Chain of n regions, caps 4, one sliding-window shock per window of r regions; fatal vs non-fatal (hit prob 0.7, marked)."""
import sys, math
from complexity import Pool, plan, mark_nonfatal
n = 30
for r in (2, 3, 4, 5, 6):
    windows = [list(range(s, s + r)) for s in range(n - r + 1)]
    fatal = [(S, 0.01) for S in windows]
    marked = [sh for S in windows for sh in mark_nonfatal(S, 0.01, {i: 0.7 for i in S})]
    mk = lambda sh: Pool([4] * n, [0.05] * n, [[0.4, 0.2, 0.2, 0.2]] * n, sh, t=3.0)
    for order in ("greedy", "minfill"):
        a, b = plan(mk(fatal), "all", order), plan(mk(marked), "all", order)
        print(f"window r={r}: {len(fatal)} fatal shocks -> {len(marked)} marked; {order:7s} width {math.log2(a):5.1f} bits -> {math.log2(b):5.1f} bits", flush=True)

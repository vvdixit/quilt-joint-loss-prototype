"""
Width of partial-footprint shocks (Paper I, Section 3): chain of 30 regions, caps 4, one shock per window of r regions,
each region hit with probability 0.7 at each event.  Min-fill widths of: the same windows as fatal shocks; Poisson
marking into fatal shocks on subsets (complexity.mark_nonfatal; Lindskog & McNeil 2003); and event_model's truncated
counts (one count per shock, Poisson tail 1e-13).  Usage: python3 event_width.py > event_width.txt
"""
import math
from event_model import EventPool, plan_event
from complexity import Pool, plan, mark_nonfatal
n, sev = 30, [[0.4, 0.2, 0.2, 0.2]]
for r in (2, 3, 4, 5, 6):
    windows = [list(range(s, s + r)) for s in range(n - r + 1)]
    fatal = Pool([4] * n, [0.05] * n, sev * n, [(S, 0.01) for S in windows], t=3.0)
    marked = Pool([4] * n, [0.05] * n, sev * n, [sh for S in windows for sh in mark_nonfatal(S, 0.01, {i: 0.7 for i in S})], t=3.0)
    ev = EventPool([4] * n, [0.05] * n, sev * n, [dict(S=S, mu=0.01, hit={i: 0.7 for i in S}) for S in windows], t=3.0, tol=1e-13)
    w_ev = math.log2(plan_event(ev))
    print(f"r={r}: fatal {math.log2(plan(fatal, 'all', 'minfill')):5.1f} bits | Poisson marking ({len(marked.shocks)} shocks) "
          f"{math.log2(plan(marked, 'all', 'minfill')):5.1f} bits | truncated counts {w_ev:5.1f} bits, certified residual {ev.residual:.1e}", flush=True)

# Step 2 · The exact solver

**Question this step answers:** how can the joint loss of a pool with many members be computed exactly, what does it cost,
and how far does it scale?

**In plain words:** in these models each *shared event* type (an earthquake or storm that hits a fixed set of members)
happens a random number of times in the term, and every time it moves each member it hits up its payout steps. Each member
is *capped* (it cannot be paid more than its cover), so beyond a few occurrences more events change nothing: the count of
each shared event can be cut at the largest cap among the members it hits without changing any payout. Once the counts of
all shared events are fixed, the members are independent (each member's own, unshared events only touch that member). The
joint distribution of payouts is therefore a **finite sum**, over capped shared-event counts, of products of small
per-member terms. No sampling is involved.

The sum has far too many terms to list, but each shared event touches only a few members. The solver adds the counts up
one at a time (*variable elimination*): summing out one event's count merges the small tables that mention it into one
new table. This is the same operation as contracting a *tensor network*, the technique used to simulate quantum systems on
classical computers, hence "quantum-inspired". The cost is set by the **largest table** the elimination has to hold. The
outputs report it as a *width* in bits: width w means about 2^w entries (9.3 bits is about 625 entries; 24 bits is about
17 million). When events pay only a few neighbouring members, the largest table stays the same size however many members
the pool has; when every pair of members shares events, it grows exponentially. Terms are in the [glossary](GLOSSARY.md).

**Three choices keep the largest table small.**
- *Elimination order.* Which count to sum out next is chosen by the min-fill rule (the step that creates the fewest new
  links), `order="minfill"` in `complexity.tw_alloc`.
- *Chain order.* A member hit by several shared events adds them up as a chain of capped partial sums. The answer does not
  depend on the order of that chain, but the table sizes do. `chain_order.best_order` tries a few orders by a dry run (no
  tables built) and keeps the narrowest: on a 30-member coast with footprints of 2 to 4 members, 24.8 bits as built against
  11.6 bits by position (`chain_order.py` docstring).
- *Tree combination.* For members hit by many events (Indian states with up to nine neighbours), `tree_combine.TreePool`
  adds the partial sums in a tree chosen by the elimination instead of a chain. On the India benchmark pools the dry-run
  width falls from 17.9 bits (best chain) to 12.3 (tree), 12.5 as built; on grids and coasts chains stay better
  (`tree_widths2.txt`). `chain_order.best_representation` picks whichever is narrowest.

**One pass gives everything.** `complexity.tw_alloc` carries the pool's total loss as a generating function (sums of losses
become products), sums everything out once (forward), then runs backwards through the same steps to get each member's
contribution (the same bookkeeping as reverse-mode differentiation). An inverse fast Fourier transform returns the whole
pool-loss distribution and, for every member, its expected payout at each pool-loss level. From these follow VaR 99.5
(the loss exceeded with probability 0.5%), TVaR 99.5 (the average loss in the worst 0.5%), and every member's **TVaR share**
(Euler allocation: the member's expected payout in those worst outcomes; the shares add up to the TVaR).
`sensitivity_exact.grad_pass` reuses the backward pass to give the derivative of the whole loss distribution with respect
to every shared-event rate and every own-event rate, in one pass.

## Run it

From inside `quilt_prototype/` with the `.venv` active. No script here reads `data/`; plain `python3` is right. Times are
from a check run on the M2 laptop with other jobs running; idle runs are faster.

```bash
python3 complexity.py          # exact pass vs brute force on random small pools; ~1-2 min; compare with complexity_validate.txt
python3 tree_combine.py        # tree combination vs brute force, 40 random pools; ~15 s
python3 two_peril_scaling.py | diff - two_peril_scaling.txt   # brief's model to 100 countries; 2-5 min; only the time column should differ
python3 sensitivity_exact.py > sens_rerun.txt                 # LONG (several minutes; not re-timed): gradients, validation, Jacobian
```

A small pool you can edit (paste into the shell from inside `quilt_prototype/`; runs in seconds):

```bash
python3 - <<'EOF'
import numpy as np
from complexity import Pool, tw_alloc, dense, dense_targets
from hetero_benchmark import tail_measures
from sensitivity_exact import grad_pass, dtvar
caps = [2, 3, 2, 4]                       # payout steps until each member is exhausted
unit = [2, 1, 3, 1]                       # loss units paid per step
own  = [0.05, 0.08, 0.04, 0.06]           # own (unshared) events per year
sev  = [np.ones(c) / c for c in caps]     # an event moves a member 1..cap steps, equally likely
shocks = [([0, 1], 0.02), ([1, 2], 0.03), ([2, 3], 0.02), ([0, 1, 2], 0.01)]   # (members hit, events per year)
pool = Pool(caps, own, sev, shocks, t=3.0, unit=unit)                          # three-year term
p, w, info = tw_alloc(pool, order="minfill")                                   # one forward-backward pass
var, tvar, shares = tail_measures(p, w)                                        # VaR99.5, TVaR99.5, TVaR shares
print("largest table:", round(2 ** info["width"]), "entries; VaR", var, "; TVaR", round(tvar, 4))
print("shares:", np.round(shares, 4), "sum", round(shares.sum(), 4))
ref = dense_targets(pool, dense(pool))                                         # brute force on the full joint lattice
print("max difference vs brute force:", f"{np.abs(p - ref['loss']).max():.1e}", f"{np.abs(w - ref['alloc']).max():.1e}")
p2, w2, dp_shock, dp_own, _ = grad_pass(pool)                                  # same pass plus derivatives
print("dTVaR / d(shared-event rate):", np.round(dtvar(p2, dp_shock), 3))
EOF
```

The README's example, one exact pass on a 100-member benchmark coast (losses in units of USD 10m; a few seconds):

```bash
python3 - <<'EOF'
from complexity import tw_alloc; from allocation_benchmark2 import make
from chain_order import best_representation; from hetero_benchmark import tail_measures
pool = make("coast", "strong", "100", 100); obj, kind, widths = best_representation(pool)
p, w, info = tw_alloc(obj, order="minfill", chunk="auto"); v, tvar, alloc = tail_measures(p, w)
print(kind, round(2 ** info["width"]), "entries; VaR", v * 10, "USD m; TVaR", round(tvar * 10, 1), "USD m; shares sum", round(alloc.sum() * 10, 1))
EOF
```

## What you should see

- **Small pool above** (check run; no saved file): largest table 256 entries; VaR 14; TVaR 15.5463 loss units; shares
  3.6544, 2.5535, 5.9502, 3.3881, summing to 15.5463; differences from brute force 2.2e-16 on both the loss distribution
  and the shares; TVaR derivatives 13.198, 5.218, 20.385, 53.148 (each member's total event rate held fixed).
- **README example** (check run): chain order chosen, largest table 625 entries (9.3 bits; 11.6 bits as built), VaR USD
  1,790m, TVaR USD 1,927.5m, 100 shares summing to the TVaR. The same pool's TVaR is in `sensitivity_exact.txt`
  (1927.5m) and its VaR in `frailty.txt` (1790m).
- **Validation** (`complexity_validate.txt`): against brute force on random pools, largest relative difference 1.4e-14 on
  P(all exhausted), the count of exhausted members and the loss distribution; the one-pass `tw_alloc` differs by at most
  3.2e-16 on the loss distribution and 4.0e-15 on the allocation weights; closed-form checks on binary pools 8.3e-16 and
  7.7e-15. A rerun can change the last digit of these round-off-sized numbers. `tree_combine.py` prints its own check
  (our run: 6.7e-16 on the loss, 7.3e-15 on the allocation weights).
- **Gradients** (`sensitivity_exact.txt`): one-pass derivatives agree with finite differences of exact passes to
  7.2e-10 – 1.1e-08. On the 100-member strong coast all 197 TVaR derivatives take 0.73 s (a plain pass 0.44 s; finite
  differences about 172 s); a likelihood-ratio estimate from plain simulation would need about 1,051 s for 10% accuracy on
  the median one. The full allocation Jacobian (every share against every rate) takes 2m exact passes: 9.7 s for 30 × 57,
  216.9 s for 100 × 197.
- **The brief's model scaled up** (`two_peril_scaling.txt`): every country keeps the ADB marginals; only the sharing
  changes. At n = 2 it reproduces the brief's E[L], P(L > 80m) and E[(L − 80m)+]. With *regional* sharing (neighbours
  plus three-country events) the largest table is 5,000 states from 5 countries up, against 10^n joint annual states:

  | Countries | 2 | 5 | 10 | 20 | 50 | 100 |
  | --- | --- | --- | --- | --- | --- | --- |
  | Time (s) | 0.01 | 0.14 | 0.59 | 4.18 | 9.71 | 35.72 |
  | TVaR 99.5 (USD m) | 124.0 | 203.9 | 279.0 | 398.6 | 681.3 | 1078.6 |

  With *all-pairs* sharing (every two countries share events) the largest table grows from 5 states (2 countries) to
  1.95e+06 (8 countries, 12.22 s) and 4.88e+07 at 10, where the exact pass is not run: simulation territory.

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `complexity.py` | `complexity_validate.txt` | `Pool`, `tw_solve`, `tw_alloc` (the one-pass solver), min-fill order, brute-force `dense` check |
| `chain_order.py` | (used by others) | dry-run search over chain orders; `best_representation` picks chain or tree |
| `tree_combine.py` | screen | tree-shaped combination of a member's shared events, with self-check |
| `tree_widths.py`, `tree_widths2.py` | `tree_widths.txt`, `tree_widths2.txt` | chain against tree widths on grids, India and the benchmark cells |
| `sensitivity_exact.py` | `sensitivity_exact.txt` | derivatives of TVaR with respect to every rate; allocation Jacobian |
| `two_peril_scaling.py` | `two_peril_scaling.txt` | brief's two-peril model with regional sharing to 100 countries, all-pairs to 8 |
| `hetero_benchmark.py`, `allocation_benchmark2.py` | (used by others) | `tail_measures` (VaR, TVaR, shares) and the benchmark pool generators (`make`) |

## Caveats

- "Exact" means exact up to floating-point round-off (about 1e-15 absolute) for the model as specified: events of a type
  hit every member in their set, severities are independent, counts are Poisson. Partial footprints and event-loss tables
  are handled by `event_model.py` (Step 4).
- The cost depends on footprint geometry, not on the number of members. Wide footprints (all-pairs sharing beyond about 8
  members, real sub-national event sets in Step 4) make the largest table too big; there simulation is the tool.
- Width is a dry-run count; actual time also depends on the number of generating-function points and on memory.
- The tree and chain-order ideas are applications of known principles from probabilistic inference (combination order,
  heterogeneous factorisation), not new in themselves.
- Run the scripts from inside `quilt_prototype/` so that they import one another.

**Next:** [Step 3 · Exact or simulate?](3_exact_vs_simulation.md): when the exact pass is faster than good simulation.

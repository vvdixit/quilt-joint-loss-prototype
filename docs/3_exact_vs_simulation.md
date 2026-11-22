# Step 3 · Exact or simulate?

**Question this step answers:** for a pool's capital and every member's share of it, when is the exact pass of Step 2
faster than well-engineered simulation, and when is simulation the better tool?

**In plain words:** simulation draws many random three-year terms and averages; its error shrinks only as one over the
square root of the number of draws, and each member's share is estimated from the few tail terms in which that member pays.
The exact pass has no sampling error and its time does not depend on the accuracy asked for, but it grows with the largest
table (Step 2). So the answer depends on the pool's geometry, its size and the accuracy wanted. We measured it on
**220 synthetic pools**: 22 cells of 10 random pools each, with members along a coast (each shared event pays 2–3, or 2–4,
neighbours; 10 to 300 members), on square grids (pairs of adjacent cells; 16 to 49 members) and on the map of India's 36
states and union territories (pairs of bordering states), each with weak or strong sharing. Simulation is the best of
four engineered estimators per pool, chosen after the fact (which favours simulation): plain event simulation, and
conditional Monte Carlo on the shared-event counts (stratified, uniformly tilted, cross-entropy tilted). Both sides are
single-core CPU times, one pool at a time. Three targets: the pool's TVaR 99.5 to 0.1%, the median member's share to 1%,
and **every member's share within max(1%, USD 0.1m)**. Terms are in the [glossary](GLOSSARY.md).

## Run it

From inside `quilt_prototype/` with the `.venv` active. The quick commands read the saved per-pool records in `bench3/`
and print to the screen (`| diff - file` prints nothing when the output is identical). Two of them also write a `.json`
next to themselves in the current folder (same content as the saved one).

```bash
python3 allocation_benchmark3_summary.py | diff - bench3/summary.txt   # main tables; ~5 s
python3 robustness_check.py | diff - robustness_check.txt              # other ways to score the benchmark; ~4 s
python3 breakeven_law.py | diff - breakeven_law.txt                    # break-even law, in sample; writes breakeven_law.json; ~2 s
python3 breakeven_heldout.py | diff - breakeven_heldout.txt            # held out; writes breakeven_heldout.json; ~2 s
python3 practice_error.py | diff - practice_error.txt                  # plain-simulation error at practical run lengths; ~3 s
python3 method_select.py | diff - method_select.txt                    # choosing the method before running; ~5 s
```

Long runs (they recompute rather than read; timings must be run on an otherwise idle machine; see the README):

```bash
OMP_NUM_THREADS=1 python3 frailty.py > frailty_rerun.txt               # LONG, roughly 10-15 min (estimated from saved timings)
OMP_NUM_THREADS=1 python3 hybrid_benchmark3.py > hybrid_rerun.txt      # LONG, 30 min or more (estimated)
# allocation_benchmark3.py (acc / time passes) and bench_large.py rebuild bench3/*.json and bench_large/*.json: hours.
```

## What you should see

**Every share within max(1%, USD 0.1m)** (`bench3/summary.txt`, rows "all"): best simulation time / exact time, median of
10 pools (above 1: exact faster); exact time in CPU seconds; width of the largest table in bits.

| Pools | Members | Width | Exact s | Weak sharing | Strong sharing |
| --- | --- | --- | --- | --- | --- |
| coast, footprints 2–3 | 10 / 30 / 100 / 300 | 9.1–9.3 | 0.03 / 0.16 / 0.76 / 9.34–9.38 | 0.40 / 4.18 / 6.20 / 5.00 | 2.17 / 16.98 / 18.96 / 33.35 |
| coast, footprints 2–4 | 30 / 100 | 11.6 | 0.53 / 3.88–3.89 | 7.56 / 7.17 | 5.71 / 4.51 |
| grid | 16 / 25 / 36 / 49 | 12.9–21.9 | 0.08 / 0.29 / 2.55–2.61 / 17.75–18.66 | 0.82 / 0.69 / 0.27 / 0.049 | 3.04 / 4.05 / 0.71 / 0.16 |
| India map | 36 | 12.5 | 0.62 | 1.53 | 0.70 |

So exact computation is faster on every share for **local footprints on pools of 30 or more members: 4–33 times** (4.18
to 33.35), and also on small strongly linked grids (3.04, 4.05) and the weakly linked India pools (1.53). Simulation is
faster at 10 weakly linked members, on all weakly linked grids, on every grid of 36 or more cells and on the strongly
linked India pools. Among pools of 30+ members, widths up to 11.6 bits all went to exact and widths of 18 bits and above
to simulation; in between it depends on the pool. On the other two targets exact is faster on all coasts of 30+ members
except the 300-member weak coast's TVaR (0.83), and on the 10-member strong coast's TVaR (2.01) and the small strong
grids (1.11–1.79); simulation is faster on the rest.

**Tolerance matters.** The second table of `bench3/summary.txt` gives simulation time against tolerance. For the 100-member
strong coast (exact 0.76 s), simulation of every share needs 92.13 s at 0.1%, 14.28 s at 1%, 1.10 s at 5% and 0.28 s at
10%. The break-even tolerance for every share on coasts of 30+ members is 2.38% to 7.73%; above it simulation is faster.
Scoring by the 90th-percentile member instead of the worst lowers the coastal ratios to 2.42–13.32
(`robustness_check.txt`); the USD 0.1m floor binds for 20–52% of members.

**A break-even law** predicts the tolerance in advance: delta* = kappa × sqrt(nV / (PE)), with n members, V the worst
share's per-draw relative variance, P the generating-function points and E the table entries the exact pass processes
(from the dry run). In sample (`breakeven_law.txt`) kappa has median 3.02 (10–90%: 1.93–4.15) and one median kappa predicts
delta* within a factor 2 in 91% of pools; the fitted slope is 0.70, not 1. Held out (`breakeven_heldout.txt`; V from a
short pilot run, cost constant from the other geometries) it is within a factor 2 in 70% of pools and 3 in 84%, but on the
2–3 coasts only 29%. `method_select.txt` turns this into a rule (dry run, then a pilot only if the exact pass is not
obviously cheap). Held out at 1%, the rule's total time is 1.34–1.43 times that of always picking the faster method,
against 2.21–2.72 for always exact and 2.18–12.75 for always simulating; at 0.3% always exact is slightly better
(1.50–1.62 against 1.74–1.76); at 3% always simulating is better for the TVaR (1.00) and the median share (1.36).

**Simulation at practical run lengths** (`practice_error.txt`, plain simulation, all 220 pools): at 10,000 terms the median
member's share has relative error 25.3% and the worst member's 47.1%, while the pool TVaR is within 1.79%; at 100,000
terms 8.0% and 14.9%, with 91% of members above 5%; at 1,000,000 terms 2.5% and 4.7%. Pool-level figures are easy for
simulation; individual shares are not. Control variates and randomised quasi-Monte Carlo did not help (`cv_rqmc.txt`:
variance ratios 0.97–1.01 and 0.90–1.20).

**Very large pools** (`bench_large_R24.txt`, 1,000-member coasts, 24 repeats): exact 132–325 s; every share at 1%, best
simulation is 13.89–17.76 times slower, but only 2.77–4.18 at 3%, and for the 90th-percentile member 3.82–7.14 at 1% and
0.73–1.24 at 3%. On coasts of 30–300 members the exact time grows about as n^2.2, and simulation's draws for every share
as n^0.68–0.81 at a cost per draw of n^1.20–1.35 (`scaling_check.txt`), so the ratio changes little over that range. The
draws plain simulation needs depend on n / E[J | tail] (members over the expected number paying in a tail term), which grows
only from 2.85 to 7.05 between 30 and 3,000 members on the strong coast (`bench_large.txt`); as pools grow further,
simulation catches up. (`bench_large.txt`'s 12-repeat ratios, 17.04–30.19, were inflated by noise in the worst member.)

**Overdispersed frequencies** (`frailty.txt`, `frailty_sim.txt`): letting each year's event rates vary by a random factor
(gamma frailty, coefficient of variation 1) raises the TVaR by 55.7% / 60.9% / 31.8% (strong coast 100, weak coast 100,
strong India) and median shares by 70.1% / 79.7% / 53.2%. Exact handles it as a mixture of 16 passes (largest quadrature
error on a share 1.2e-05); the plain-simulation-to-exact ratio on the coasts falls from 166.2 and 184.0 to 7.4–30.7.

**Long-range shocks** (`hybrid_benchmark3.txt`): a few events that link distant members widen the table. With a good
chain order, pools with 4 or 8 long-range shocks are fully exact in 0.45–4.56 s. With 12 on 30 members (25.9 bits, not
run) the hybrid (condition on the long-range counts, eliminate the rest exactly) gives a certified bound of 5.3e-02 of the
largest share at K = 3 in 59.66 s and 1.8e-03 at K = 4 in 237.95 s; cross-entropy simulation reaches 1% in a median 1.4 s
and 0.1% in a median 117.4 s. The hybrid pays only when a certificate at high accuracy is wanted.

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `allocation_benchmark3.py`, `mc_baselines.py` | `bench3/*.json` | the 220-pool runs: exact pass and four simulation estimators |
| `allocation_benchmark3_summary.py` | `bench3/summary.txt`, `bench3/summary.json` | ratios, intervals, break-even tolerance, time against tolerance |
| `robustness_check.py` | `robustness_check.txt` | one pass, single estimators, 90th-percentile member, no floor |
| `breakeven_law.py`, `breakeven_heldout.py` | `breakeven_law.txt`, `breakeven_heldout.txt` (+ `.json`) | the break-even law, in sample and held out |
| `method_select.py` | `method_select.txt` | choosing exact or simulation before running either |
| `practice_error.py`, `cv_rqmc.py` | `practice_error.txt`, `cv_rqmc.txt` | plain-simulation error at 10^4–10^6 terms; control variates, quasi-Monte Carlo |
| `bench_large.py`, `scaling_check.py` | `bench_large_R24.txt`, `bench_large.txt`, `scaling_check.txt` | 1,000–3,000 members; growth rates |
| `frailty.py`, `frailty_sim.py` | `frailty.txt`, `frailty_sim.txt` | overdispersed annual frequencies |
| `hybrid.py`, `hybrid_benchmark3.py` | `hybrid_benchmark3.txt` | long-range shocks, certified bounds |

## Caveats

- The pools are synthetic. Real sub-national event sets have much wider footprints, and there simulation wins (Step 4).
- "Weak" and "strong" are labels of the pool generators; read dependence from the shared-event share column of
  `bench3/summary.txt` (for example the "weak" 2–4 coasts have 61–66%, more than the "strong" ones, 48–53%).
- Times are single-core CPU seconds on one laptop and move with load (up to about 3 times); break-even tolerances move
  with the square root of the time ratio. Picking the best simulation estimator after the fact favours simulation;
  both sides are NumPy code on one core, not tuned compiled code.
- The exact pass's speed advantage is real only for local footprints, 30+ members and tolerances of a few per cent or
  tighter. Elsewhere its value is the absence of sampling error: reference values, certified bounds, exact derivatives.

**Next:** [Step 4 · Real event sets](4_real_event_sets.md): what happens on pools built from public hazard data.

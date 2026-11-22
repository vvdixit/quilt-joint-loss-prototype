# Step 6 · Accuracy per query: quantum amplitude estimation against the brief's samplers

**Question this step answers:** for the same number of runs (classical) or queries (quantum), is quantum amplitude
estimation more accurate than the brief's four samplers on the 25 benchmark cells?

**In plain words:** each benchmark number (for example the chance that both countries are exhausted in the three-year
term) is a probability or an expected value. Quantum amplitude estimation (QAE) encodes that number as an *amplitude*: the
probability of measuring a "good" outcome after a circuit runs. One *query* is one call of the loading-and-payout circuit
(or its inverse); a *Grover step* applies it twice and sharpens the signal, so a shot after k Grover steps costs 2k + 1
queries. The brief's samplers (plain Monte Carlo, Sobol, stratified, importance sampling) get the same budget in simulated
paths. We compare relative error (RMSE over 500 repeats, with 95% bootstrap intervals) at 16,384 queries or paths.
A cell is a **win** or a **loss** when the two intervals do not overlap, otherwise a **tie**. Terms are defined in
[GLOSSARY.md](GLOSSARY.md).

Two estimators turn shots into an answer. **MLAE** (maximum-likelihood amplitude estimation) runs a fixed schedule of
depths k = 0, 1, 2, 4, ..., with at least 64 shots at each, and fits the amplitude by maximum likelihood. **IQAE**
(iterative amplitude estimation, Grinko et al. 2021) picks each next depth from its current confidence interval. With
*importance-sampled loading* the circuit loads the brief's own importance-sampling proposal instead of the true law, and
folds the correction weight (the *likelihood ratio* w = p/q along a path) into the payoff, scaled by a constant W that must
be at least the largest weighted payoff. That makes the amplitude larger, so fewer queries reach a given relative error.
**Everything in this step is a noise-free simulation.** Under noise the picture reverses (see Caveats).

## Run it

All commands run from inside `quilt_prototype/` with the `.venv` of the README active. Each script prints to the screen;
write to a new file name and compare, so the saved outputs stay untouched.

```bash
python3 run_demo.py                     # prints the saved headline tallies; under a minute
python3 brief_samplers.py > my_brief_samplers.txt          # the brief's four samplers, 500 repeats; about 2 min
```

Plain loading (the loader holds the exact three-year law), MLAE and IQAE:

```bash
python3 quantum_per_query25.py > my_qpq25.txt     # MLAE, 25 cells + schedule sensitivity; about 15 min
python3 quantum_iqae25.py > my_iqae25.txt         # IQAE, 25 cells + base at 4,096 / 65,536; several minutes or more
```

Importance-sampled loading, first with the exact W, then with the bound W' (the headline):

```bash
python3 quantum_is25.py > my_is25.txt               # exact W from a max-product pass; several minutes or more
python3 quantum_is25_bound.py > my_is25_bound.txt   # W' from the annual law only (headline); several minutes or more
python3 gate_is_weight.py > my_gate_is_weight.txt   # loaders + weight built from gates, all 10^6 paths checked
```

Controls and stronger classical baselines:

```bash
python3 is_control.py > my_is_control.txt           # classical IS with the same proposal; W by max-product vs enumeration
python3 is_weight_check.py > my_is_weight_check.txt # weight as four bounded rotations, checked on all 10^6 paths
python3 strong_classical.py > my_strong_classical.txt   # power-tilted IS, best per cell after the fact; about 1 h
python3 strong_classical_tally_bound.py             # re-tallies quantum_is25_bound.txt against strong_classical.txt; ~1 s
```

Full-depth replays (needs `requirements-quantum.txt`; the argument picks the study):

```bash
python3 full_depth_circuits.py plain-mlae > my_fd_plain_mlae.txt
python3 full_depth_circuits.py plain-iqae > my_fd_plain_iqae.txt
python3 full_depth_circuits.py is > my_fd_is.txt    # 22-qubit statevector at every depth up to 511
```

The run times marked "several minutes or more" were not re-timed for this guide; the full-depth replays are the slowest of
the set. `gate_is_weight.py` and `strong_classical*.py` read saved outputs (`quantum_is25_bound.txt`, `quantum_is25.txt`,
`strong_classical.txt`), so run them after the files they read.

## What you should see

**Plain loading** (`quantum_per_query25.txt`, tally on line 29): MLAE **16 wins, 1 tie, 8 losses**. It loses all five
expected-loss cells to Sobol (0.4-0.7% against 0.2%), excess loss under the independent and rain-cover scenarios (7.3% and
7.2% against 3.0% and 3.4%) and exhaustion under the independent scenario (57.8% against 47.6%). Base exhaustion: 20.6% against the best sampler's 26.9%. IQAE (`quantum_iqae25.txt`, line 29):
15 wins, 4 ties, 6 losses.

**Importance-sampled loading, exact W** (`quantum_is25.txt`, line 29): MLAE 25 wins of 25; IQAE 21 wins, 4 ties. Exact W
needs a max-product pass over the capped three-year lattice, which is as wide as the exact classical solution.

**Headline: importance-sampled loading with the bound W'** (`quantum_is25_bound.txt`, tally on line 30). W' uses only the annual
law, the proposal and the payoff rule; it is at least W in every cell, so the amplitude is smaller than with exact W
(1.0-5.6 times the plain amplitude, against up to about 7.3 times with exact W). Result at 16,384 queries against the best of the
brief's four samplers:

| Estimator | Wins | Ties | Losses |
| --- | --- | --- | --- |
| MLAE, W' (headline) | 20 | 5 | 0 |
| IQAE, W' | 21 | 4 | 0 |

The five MLAE ties are the five expected-loss cells (0.23-0.26% against Sobol's 0.20-0.22%). Base joint exhaustion:
**9.06% against 26.92%** for the brief's importance sampler (line 9). Other budgets, base scenario (lines 33-43): MLAE wins
8 of 10 and loses expected loss at both 4,096 (0.91% against 0.69%) and 65,536 (0.09% against 0.06%).

**Why the headline uses MLAE, not IQAE.** IQAE has one more win, but three of its ties hide much larger errors on expected
loss: 0.42% against 0.22% (base), 1.90% against 0.22% (common shock) and 0.89% against 0.20% (rain stress), 2 to 9 times
worse. They count as ties only because IQAE's intervals are wide. MLAE's expected-loss errors stay within 1.3 times Sobol's.

**Gate-built loader and weight** (`gate_is_weight.txt`). Loaders are Mottonen rotation trees (255 Ry and 254 CX a year);
the running capped states use 1,012 Toffoli gates per pass and are checked on all 1,000,000 paths (states correct, ancillas clean,
data unchanged). Over all 25 cells the gate-built path amplitudes differ from the ideal ones by at most 5.6e-14, and the
total amplitude by at most 5.1e-13 relative. The direct build costs 132,349 rotations and about 7.25e6 T per application.

**Controls** (`is_control.txt`). Classical importance sampling with the same proposal does not close the gap: base
exhaustion 28.1% (26.7% at the best mix chosen after the fact); a stronger L^4 tilt gives 13.4%. W from the max-product
pass equals enumeration of all 10^6 paths (relative difference at most 3.3e-16); the naive bound (max p/q)^3 would shrink
the amplitude to 0.34-0.51 of plain loading.

**Stronger baselines** (`strong_classical_tally_bound.txt`, last lines). Against power-tilted samplers (tilt up to L^12,
best per cell after the fact) plus the brief's four, W' MLAE scores **16 wins, 8 ties, 1 loss** (rain-cover exhaustion,
8.90% against 7.52%); IQAE 16 wins, 9 ties. Base exhaustion: 9.06% against 12.42%.

**Full-depth replays.** With every shot drawn from the circuits' own statevector probabilities at its depth, the three
replayed tables are identical to the emulated ones (only blank lines differ). Circuit against the sin^2((2k+1)θ) law:
6.3e-11 for the 8-qubit plain circuits to k = 2,047 (`full_depth_plain_mlae.txt`, line 49), 1.9e-13 for the 22-qubit
importance-sampled circuit to k = 511 (`full_depth_is.txt`, line 46).

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `brief_samplers.py` | `brief_samplers.txt` | the brief's four samplers, 4,096 / 16,384 / 65,536 paths, 500 repeats |
| `quantum_per_query25.py` | `quantum_per_query25.txt` | plain loading, MLAE, 25 cells; schedule sensitivity (16 / 32 / 64 shots per depth) |
| `quantum_iqae25.py` | `quantum_iqae25.txt` | plain loading, IQAE, 25 cells and base budgets |
| `quantum_is25.py` | `quantum_is25.txt` | importance-sampled loading, exact W |
| `quantum_is25_bound.py` | `quantum_is25_bound.txt` | importance-sampled loading, bound W' (headline) |
| `gate_is_weight.py` | `gate_is_weight.txt` | loaders and weight from gates, verified on all 10^6 paths; gate and T counts |
| `is_weight_check.py` | `is_weight_check.txt` | weight factorised into four bounded rotations (max-product tables) |
| `is_control.py` | `is_control.txt` | classical IS with the same proposal; W by max-product against enumeration |
| `strong_classical.py` | `strong_classical.txt` | power-tilted IS baselines against the exact-W run |
| `quantum_is25_mlae_ci.py`, `strong_classical_tally.py` | `quantum_is25_mlae_ci.txt`, `strong_classical_tally.txt` | MLAE intervals for the exact-W run; tally 23 wins, 2 ties |
| `strong_classical_tally_bound.py` | `strong_classical_tally_bound.txt` | W' run against the stronger baselines |
| `full_depth_circuits.py` | `full_depth_plain_mlae.txt`, `full_depth_plain_iqae.txt`, `full_depth_is.txt` | replays with shots from circuit statevectors |

## Caveats

- **Noise-free only.** With two-qubit error 10⁻³ or 10⁻⁴ the base-scenario circuits lose on every target, even with a
  noise-aware fit (`quantum_per_query.txt`, lines 30-49); the weight
  alone has about 22,764 two-qubit gates, so at 10⁻³ almost no signal survives one application (`qae_is_cost.txt`).
- **The weight's rotation angles come from max-product tables on the bond's 100-state capped lattice** (the same lattice
  the exact classical pass uses). Only W' avoids that pass. A cheaper arithmetic route (about 3.4-3.6e4 extra T per
  Grover step, `qae_is_cost.txt`) would avoid the tables, but it is an estimate and is not built.
- **Plain loading holds the exact three-year distribution**, so the plain-loading runs test the estimation step only.
- The full-depth `is` replay reproduces the **exact-W** run (`quantum_is25.txt`), not the W' headline. The W' circuit is
  covered by `gate_is_weight.txt`: since the gate-built operator matches the ideal one to 5e-13, its Grover statistics
  follow the same law.
- The per-query test is against samplers only. Conditional Monte Carlo on shared-event counts, and the exact pass (all
  25 values in milliseconds, `adb_check.txt`), are left out by design; Step 7 shows conditional Monte Carlo beats quantum
  per query on larger pools.
- Queries are not time. A query on a fault-tolerant machine costs tens of thousands of T gates; the brief's importance
  sampler reaches all five targets to 1% in 3.8 s on a laptop (`is_time.txt`). See Step 7.
- Schedule choice matters: with 16 shots per depth plain MLAE wins only 2 of 15 base-scenario cells (`quantum_per_query25.txt`,
  section B). The power-tilt baselines are chosen per cell after the fact, which favours classical.

## Next

[Step 7 · Scaling and resources](7_scaling_and_resources.md)

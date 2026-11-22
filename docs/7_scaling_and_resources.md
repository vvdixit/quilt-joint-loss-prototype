# Step 7 · Scaling and resources: does it scale, and what would it cost?

**Question this step answers:** as pools grow beyond two countries, does quantum amplitude estimation keep its per-query
edge, and what would an error-corrected machine need (qubits, T gates, time) to beat a laptop?

**In plain words:** Step 6 counted queries. Here we ask two further questions. First, *scaling*: we extend the brief's
two-peril model to n countries and compare accuracy per query against stronger classical estimators, including
*conditional Monte Carlo*, which simulates only the shared-event counts and computes each country's payout exactly given
them. Second, *cost*: a query on a fault-tolerant machine is not free. Such machines run on error-corrected *logical
qubits*, and their expensive operation is the *T gate*; run time is set by how many T gates are needed and how fast the
machine can make them (10⁵, 10⁶ or 10⁸ per second are used as scenarios). Terms are in [GLOSSARY.md](GLOSSARY.md).

The **amplitude-estimation constant** C links queries to accuracy: relative error ≈ C / (Grover steps × √a), where a is
the amplitude. The ideal value is π; we measure what our estimators actually achieve and use that. All quantum results
here are construction estimates or emulations at exact amplitudes; no circuit at these sizes was built or run.

## Run it

From inside `quilt_prototype/`, `.venv` active. Write to new file names so the saved outputs stay as they are.

Scaling of accuracy per query (read `two_peril_scaling.py` pools; the later scripts read the earlier outputs):

```bash
python3 qae_scaling_per_query.py > my_qspq.txt     # 20 rows, 2-100 countries; per-row times in the output add up to about 2 h
python3 qae_scaling_per_query.py quick             # any argument: regional 2 and 5 countries only, a few minutes
python3 cmc_scaling.py > my_cmc.txt                # conditional MC, same cells; reads qae_scaling_per_query.txt; ~10 min
python3 a16_tally.py                               # tallies over the 18 distinct cells; ~1 s
python3 qme_emulation.py > my_qme.txt              # quantum mean estimation, emulated; reads cmc_scaling.txt; ~30 min
python3 quantum_scaling.py > my_qscale.txt         # loader qubits and T per Grover step, 2-100 countries; not re-timed
python3 qme_oracle_cost.py > my_qme_oracle.txt     # T cost of the conditional-value oracle; about 100 s
python3 contagion_per_query.py > my_contagion.txt  # random-network contagion, 6-12 countries; per-row times sum to ~3 min
```

Fault-tolerant cost for the bond (all quick, arithmetic on saved results):

```bash
python3 qae_constant.py          # measured C from quantum_iqae25.txt / quantum_per_query25.txt; ~5 s
python3 ft_end_to_end.py         # one machine end to end: factories, data qubits, wall-clock; ~15 s
python3 ft_tdepth.py             # T-depth limit and parallel copies; ~20 s
python3 physical_qubits.py       # rule-of-thumb surface-code qubits, no factories; ~5 s
python3 deepest_circuit.py       # deepest single circuit against a 10^6-operation machine; <1 s
python3 is_time.py               # the brief's importance sampler, time for all five targets to 1%; ~15 s
python3 -I qae_real.py data/usgs/usgs_centralasia_M5_1973_2025.csv data/india/geoBoundaries-IND-ADM1_simplified.geojson > my_qae_real.txt   # ~2 min
```

## What you should see

**Loader size as countries grow** (`quantum_scaling.txt`, estimated, not transpiled). With regional sharing the
structure-based loader needs **33 / 405 / 4,458 logical qubits** at 2 / 10 / 100 countries and about 1.1e4 / 1.1e5 / 1.2e6
T per Grover step: roughly linear in n. Every-pair sharing at 100 countries needs 40,414 qubits and 7.1e6 T per step.

**Accuracy per query as pools grow** (`qae_scaling_per_query.txt`; targets P(L > VaR99.5) and P(L > VaR99.95), 16,384
queries or draws). Against the best tilted event simulation, quantum wins most rows: tally over 18 distinct cells
(`a16_tally.txt`) MLAE 16 wins, 1 tie, 1 loss; IQAE 17 wins, 1 tie. The margin narrows with size: regional MLAE ratios
fall from 4.9-5.1 at 2 countries to 1.85 and 0.81 (a loss, VaR99.95) at 100, because the importance weight W tends to 1
(no gain) from about 50 countries.

**Conditional Monte Carlo beats quantum per query** (`cmc_scaling.txt`, `a16_tally.txt`). Against the best of tilted
simulation and conditional Monte Carlo, over the 18 distinct cells: **MLAE 0 wins, 2 ties, 16 losses; IQAE 2 wins, 6 ties,
10 losses**. On every-pair pools conditional Monte Carlo reaches 0.56-0.79% where QAE gives 0.8-4.3%.
(`cmc_scaling.txt` itself tallies all 20 rows, counting the two-country cell twice: 0 / 2 / 18 and 2 / 7 / 11.)

**Quantum mean estimation on the conditional value** (`qme_emulation.txt`, emulated, Montanaro's method, C = 6.96 per
Grover step = 2 queries). It beats conditional Monte Carlo in all 18 cells, but only by **1.11-3.11 times** (median 1.61),
shrinking as pools grow (2.5-6.6 times at the ideal C = π). The catch is the oracle: computing the conditional value
reversibly at every query costs **156-4,283 times** a plain Grover step's T at 24 bits for 2-100 countries
(`qme_oracle_cost.txt`; 276-7,613 at 32 bits). That route is closed for this model.

**Contagion, the Phase 2 case** (`contagion_per_query.txt`). When one country's damage raises its neighbours' risk, no
conditioning shortcut is known. On random-network contagion (6-12 countries) plain QAE loses badly on rare targets
(better in 2 of 12 rows). A quantum mean estimator on the cross-entropy importance-sampling value (emulated) is 0.89-1.51
times as accurate as CE-IS at 16,384 queries and 7.49-12.68 times at 1,048,576. Wall-clock to 1% on P(all exhausted) at
1e8 T/s: n = 6, 8.0 s classical against 80 s quantum; n = 10, 527 s against 557 s; n = 12, 4,490 s (one core) against
1,410 s. The crossover is on a 1e-14 target; on priced targets (P(half exhausted), 4e-4 to 2e-3) CE-IS reaches 1% in seconds.

**Measured constant** (`qae_constant.txt`): median **C = 6.96 (IQAE)** and **10.06 (MLAE)** against the ideal π = 3.14.
`qae_real.txt` costs plain QAE at the ideal π; `qae_constant.txt` rescales it by 6.96 / π = 2.22. For the bond's five
targets to 1%: 7.0 h / 42 min / 25 s at 10⁵ / 10⁶ / 10⁸ T/s becomes **16 h / 1.6 h / 56 s**. Central Asian event set:
3.3 d / 7.8 h / 4.7 min; India: 1.2 d / 2.8 h / 1.7 min.

**One machine end to end** (`ft_end_to_end.txt`, C = 6.96, physical error 10⁻³, 1 µs cycle, Litinski factories): all five
bond targets need 7.83e9 T: 21.8 h / 2.18 h / 1.31 min with 10 / 98 / 9,750 factories and 5.56e5 / 3.97e6 / 3.81e8
physical qubits at 10⁵ / 10⁶ / 10⁸ T/s.

**T-depth** (`ft_tdepth.txt`, MLAE constant 10.06): one machine runs at most about 3.2e6 T/s at 1 µs per T layer; all five
targets take 58.9 min / 9.81 h / 26.5 h at 1 / 10 / 27 µs per layer. About 128 parallel copies bring this to 23.9 s /
3.99 min / 10.8 min. So 10⁸ T/s needs parallel copies, not just more factories.

**Physical qubits, rule of thumb** (`physical_qubits.txt`, no factories): code distance 23-29; 1.04e5-1.43e5 for the bond,
1.11e6-1.25e6 for the Central Asian and India pools.

**Deepest circuit against AWS's planned 2028 machine** (about 10⁶ operations; `deepest_circuit.txt`). At ±10% the joint
attachment (7.5e4 T) and pool-loss (1.4e5 T) circuits fit; joint exhaustion (5e6 T) does not. At ±1% nothing fits; joint
attachment comes closest (9.7e5 T plus 5.4e4 two-qubit gates, about 1.02e6 operations, marked "exceeds").

**What the laptop does** (`is_time.txt`): the brief's importance sampler reaches all five bond targets to 1% in **3.8 s**
(1.25e7 paths, 0.307 µs per path). The exact pass gives all 25 values in milliseconds (`adb_check.txt`).

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `two_peril_scaling.py` | `two_peril_scaling.txt` | the brief's model to 100 countries (pools used below) |
| `quantum_scaling.py` | `quantum_scaling.txt` | structure-based loader: qubits, T per step, break-even probability |
| `qae_scaling_per_query.py` | `qae_scaling_per_query.txt` | QAE vs plain and tilted event simulation, 2-100 countries |
| `cmc_scaling.py`, `a16_tally.py` | `cmc_scaling.txt`, `a16_tally.txt` | conditional Monte Carlo; tallies over 18 distinct cells |
| `qme_emulation.py` | `qme_emulation.txt` | quantum mean estimation on the conditional value (emulated) |
| `qme_oracle_cost.py` | `qme_oracle_cost.txt` | T cost of the conditional-value oracle |
| `contagion_per_query.py` | `contagion_per_query.txt` | contagion: CE-IS vs plain QAE and quantum mean estimation |
| `qae_constant.py` | `qae_constant.txt` | measured C; fault-tolerant times rescaled by 2.22 |
| `qae_real.py` | `qae_real.txt` | plain-QAE cost at ideal π: bond, Central Asia, India |
| `ft_end_to_end.py`, `ft_tdepth.py` | `ft_end_to_end.txt`, `ft_tdepth.txt` | factories, physical qubits, T-depth, parallel copies |
| `physical_qubits.py`, `deepest_circuit.py` | `physical_qubits.txt`, `deepest_circuit.txt` | surface-code rule of thumb; deepest circuit vs 10⁶ operations |
| `is_time.py` | `is_time.txt` | wall-clock of the brief's importance sampler |

## Caveats

- **No wall-clock advantage for the bond.** 3.8 s on a laptop against 56 s to 1.3 min at the most optimistic T rate
  (10⁸ T/s), and that rate needs hundreds of millions of physical qubits and parallel copies.
- Every quantum result here is noise-free and either emulated at exact amplitudes or a construction estimate. The
  quantum side is favoured where choices had to be made (σ taken as known and logarithmic factors dropped in the mean-estimation
  and contagion studies); the loader and oracle T counts are construction estimates, not transpiled circuits.
- Classical times are single-core NumPy and vary with load: a rerun of `is_time.py` beside another job gave 9.0 s rather
  than 3.8 s. Break-even probabilities from such times shift with their square.
- The every-pair test pool is symmetric and could be lumped exactly; pools with distinct rates cannot.
- Contagion results beyond 8 countries rely on importance-sampling truth, and T-depth is not modelled there.
- Any advantage needs error-corrected hardware and very rare targets. Phase 2 tests contagion at 8-12 countries on
  priced targets, where no classical shortcut is known.

## Next

[Back to the README](../README.md)

# Quilt (QUantum-Inspired Loss Tensors): lightweight prototype

**Team Quilt, UNSW Sydney (rCITI). ADB Quantum Innovation Challenge: Joint-Loss Modelling for Disaster Risk Financing.**
Contact: Prof Vinayak Dixit (v.dixit@unsw.edu.au); A/Prof Divya Nair (d.jayakumarnair@unsw.edu.au).

> **Confidential, for evaluation only.** Several scripts and outputs (among them `adb_model.py`, `adb_check.py` and
> `adb_check.txt`) use model parameters and reference values from the Challenge brief, which is covered by the Challenge
> non-disclosure terms. The results support manuscripts in preparation. See `LICENSE.txt`: the package is provided to ADB
> and its Challenge partners for evaluation only and may not be redistributed.

## In brief

Disaster relief bonds and regional catastrophe pools pay each member when its own trigger is met. To price them, and to
share the capital fairly, one needs the joint behaviour of payouts across members, especially in the rare years when
several are hit at once. These numbers are usually estimated by simulation, and their accuracy is rarely checked. This
prototype computes them exactly where that is possible, shows when simulation is the better choice, and tests what quantum
amplitude estimation could and could not add. Its quick start reproduces the ADB benchmark in seconds.

## Where each Challenge request is answered

The first page of the technical annex (proposal PDF, page 15) maps every evaluation criterion and briefing request to its page. In short:
one-to-one benchmark, Table 1 (all 25 values; the brief's four samplers re-implemented) · accuracy per query, Table 6 and Annex A11, A13, A14
(importance-sampled loading, gate-built weight: 20 wins, 5 ties; classical controls) · contagion, Annex A17 · end-to-end machine, Annex A18 · scaling, Annex A12, A13, A15, A16 · credits and the 2028 machine,
Section 3.5 · risks with backups, Section 4 · spillover, p. 7 box · AI use, below. The official benchmark repository was requested from
the organisers and had not arrived at submission.

## What the prototype does

1. **Exact joint-loss solver (quantum-inspired).** For multi-region pools with capped payouts and common shocks (the class of
   the ADB Kyrgyz Republic–Tajikistan bond), the joint payout distribution is a finite sum over capped shock counts. The solver
   eliminates those counts along the shock geometry, which is closely related to tensor-network contraction. One forward and one
   backward pass gives the pool-loss distribution, VaR, TVaR, every region's TVaR allocation and the TVaR's derivative with
   respect to every shock rate (`complexity.py`, `tw_alloc`).
2. **A diagnostic of when exact computation pays.** A dry run counts the states (table entries) the exact pass needs. A
   break-even law (`breakeven_law.py`, `breakeven_heldout.py`) predicts whether exact computation or simulation is cheaper
   for a target precision.
3. **Quantum amplitude estimation (QAE) track:**
   - a gate-level payout oracle (`gate_oracle.py`);
   - Qiskit circuits, transpiled to all-to-all and IBM heavy-hex connectivity, with a noisy Aer simulation of an 8-qubit
     joint-attachment circuit (`qiskit_circuit.py`);
   - fault-tolerant resource estimates in logical qubits, T counts and run times (`qae_real.py`, `qae_resources.py`).
4. **Benchmarks:** 220 synthetic pools against engineered Monte Carlo, plus real event sets built from public hazard data
   (Central Asia, India, the Philippines' parametric programme, the US coast).

Every result in the technical proposal comes from a saved output in this folder (see *Results map*).

## Hardware and simulator details

- **Classical:** Apple M2 laptop, 24 GB RAM, macOS; single-threaded CPU timings (`OMP_NUM_THREADS=1`) unless stated. No GPU.
- **Quantum:**
  - No quantum hardware was used.
  - Circuits are built and transpiled with Qiskit 2.6.2 and simulated with Qiskit Aer 0.18.2: statevector and a
    density-matrix noise model (depolarising two-qubit error of 10⁻³ and 3 × 10⁻³, plus readout error); the five-target circuits of `quantum_per_query.py` at 10⁻³ and 10⁻⁴.
  - Transpilation targets are all-to-all and IBM heavy-hex coupling maps.
  - Fault-tolerant costs are analytic estimates: surface-code logical qubits, T counts, and T rates of 10⁵ / 10⁶ / 10⁸ per second.
- `quantum_qae.py` is a noise-free *emulation*: a statevector Grover iterate with an ideal phase oracle, and IQAE simulated
  from the exact amplitude. The gate-level oracle is in `gate_oracle.py` and `qiskit_circuit.py`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy 2.5.4, scipy 1.18.1: everything except the circuit scripts
pip install -r requirements-quantum.txt  # optional: qiskit 2.6.2, qiskit-aer 0.18.2, amazon-braket-sdk 1.128.1
```

Use Python 3.12.2 with `requirements.txt` (`.venv`); every saved output reproduces there, apart from measured timings (they vary with machine load, up to about 3×, and break-even probabilities computed from them shift with their square) and the unseeded Braket shots in `braket_local_test.txt` (a rerun gave 2.0% where the saved run shows 1.1%). A few early outputs were first produced with Python 3.9.6 and give the same numbers;
`scaling_n.py` needs Python 3.12 or later. Run scripts from inside this folder (`run_demo.py` works from anywhere). Scripts that read the raw downloads in `data/` directly are run with `python3 -I`, as their rows below show; scripts that read the derived `.npz` tables import local modules and are run without `-I`.

## Quick start (minutes)

| Command | What it shows | Expected output | Time |
| --- | --- | --- | --- |
| `python3 run_demo.py` | one-command demo: 25 values checked to the brief's precision, the brief's samplers run live, live 8-qubit circuit check (needs Qiskit), headline results from saved outputs | screen | under a minute (about 10 s warm) |
| `python3 adb_check.py > adb_check.txt` | all 25 ADB reference values (5 targets × 5 scenarios), exact | `adb_check.txt` | seconds (a few ms per scenario) |
| `python3 brief_samplers.py > brief_samplers.txt` | the brief's four samplers (Monte Carlo, Sobol, stratified, importance) at 4,096 / 16,384 / 65,536 paths, 500 repeats, same seeds as the quantum comparison (proposal Table 1; Table 6 sampler columns) | `brief_samplers.txt` | 2 min |
| `python3 complexity.py > complexity_validate.txt` | exact pass against dense matrix exponentiation on random pools | `complexity_validate.txt` | minutes |
| `python3 gate_oracle.py` | gate-level payout oracle, checked on all 10⁶ paths | `gate_oracle.txt` | 10 s |
| `python3 qiskit_circuit.py` | Qiskit circuits, transpiled gate counts, noisy amplitude estimation | `qiskit_circuit.txt` | about 20 min |
| `python3 braket_local_test.py` | The coarse 8-qubit joint-attachment circuits of `qiskit_circuit.py` Part 2 (not the five-target circuits of `quantum_per_query.py`) rebuilt in the Amazon Braket SDK, sampled shots on Braket local simulators (noise-free and noisy) | `braket_local_test.txt` | about 5 min |
| `python3 -I qae_real.py data/usgs/usgs_centralasia_M5_1973_2025.csv data/india/geoBoundaries-IND-ADM1_simplified.geojson > qae_real.txt` | fault-tolerant QAE cost on the bond, event set and India | `qae_real.txt` | 2 min |
| `python3 practice_error.py` | error of simulated regional allocations at practical run lengths | `practice_error.txt` | seconds |

Example: one exact pass on a 100-region coast pool, with every regional allocation:

```python
from complexity import tw_alloc; from allocation_benchmark2 import make
from chain_order import best_representation; from hetero_benchmark import tail_measures
pool = make("coast", "strong", "100", 100); obj, kind, _ = best_representation(pool)
p, w, info = tw_alloc(obj, order="minfill", chunk="auto"); v, tvar, alloc = tail_measures(p, w)   # ~1 s
```

## Core files (start here)

The proposal's main results rest on these; everything else in the package is supporting research, listed in the results map below.
- `adb_model.py`, `adb_check.py`: the ADB model, all 25 reference values, the brief's four samplers.
- `complexity.py`, `chain_order.py`, `tree_combine.py`: the exact pass (loss distribution, VaR, TVaR, every member's share).
- `two_peril_scaling.py`: the brief's model extended to 100 countries.
- `gate_oracle.py`, `qiskit_circuit.py`, `quantum_per_query.py`: the circuits, gate counts and noise runs.
- `quantum_per_query25.py`, `quantum_iqae25.py`, `quantum_is25.py`, `full_depth_circuits.py`: accuracy per query on the 25 cells, simulated at full depth.
- `strong_classical.py`, `qae_scaling_per_query.py`, `cmc_scaling.py`: quantum against stronger classical estimators, on the bond and as pools grow.
- `quantum_scaling.py`, `qae_constant.py`, `qae_real.py`: resources and fault-tolerant cost.
- `run_demo.py`: one command that checks the 25 values, runs the samplers and a live circuit, and prints the headline results.

## Results map (claim → script → saved output)

| Result | Script(s) | Output(s) |
| --- | --- | --- |
| 25 ADB reference values exact | `adb_check.py`, `adb_model.py` | `adb_check.txt` |
| One-to-one comparison with the brief's four samplers (proposal Table 1, Table 6 sampler columns) | `brief_samplers.py` (`bottleneck.py`: same at 16,384 / 131,072 paths, 30 repeats) | `brief_samplers.txt`, `bottleneck.txt` |
| 220-pool benchmark: exact against engineered Monte Carlo (coasts, grids, India) | `allocation_benchmark3.py`, `allocation_benchmark3_summary.py`, `mc_baselines.py` | `bench3/*.json`, `bench3/summary.txt` |
| Robustness of the benchmark | `robustness_check.py` | `robustness_check.txt` |
| Combination order and tree widths | `chain_order.py`, `tree_combine.py`, `tree_widths.py`, `tree_widths2.py` | `tree_widths.txt`, `tree_widths2.txt` |
| Large pools (1,000–3,000 regions) | `bench_large.py`, `scaling_check.py`, `scaling_plain.py` | `bench_large.txt`, `bench_large_R24.txt`, `scaling_*.txt` |
| Break-even law (in sample and held out) | `breakeven_law.py`, `breakeven_heldout.py` | `breakeven_law.txt`, `breakeven_heldout.txt` |
| Allocation error at practical run lengths; control variates, quasi-Monte Carlo | `practice_error.py`, `cv_rqmc.py` | `practice_error.txt`, `cv_rqmc.txt` |
| TVaR derivatives in one pass; allocation Jacobian | `sensitivity_exact.py` | `sensitivity_exact.txt` |
| Mitigation-budget optimisation | `mitigation_opt.py` | `mitigation_opt.txt` |
| Overdispersed (gamma-frailty) frequencies | `frailty.py`, `frailty_sim.py` | `frailty.txt`, `frailty_sim.txt` |
| Long-range shocks, certified bounds | `hybrid.py`, `hybrid_benchmark3.py` | `hybrid_benchmark3.txt` |
| Event-loss tables (event model) | `event_model.py`, `elt_tree.py`, `elt_condmc.py` | `event_model_validate.txt` |
| Central Asia event set (USGS) | `event_set.py`, `event_set_elim.py` (`-I`) | `event_set.txt`, `event_set_elim.txt` |
| India 36 states, earthquakes (USGS) | `india_event_set.py`, `india_event_exact.py`, `india_hybrid.py`, `india_condmc_main.py`, `india_full_exact.py`, `india_trigger_width.py` | the matching `.txt` |
| Philippines 25-province typhoon programme (IBTrACS) | `phl_typhoon.py`, `phl_analysis.py` | `phl_typhoon.txt`, `phl_analysis.txt` |
| US 231 coastal counties, hurricanes (HURDAT2) | `us_hurricane.py`, `us_width.py`, `phl_analysis.py` | `us_hurricane.txt`, `us_width.txt`, `us_analysis.txt` |
| India districts, floods (DFO archive) | `flood_footprints.py` | `flood_footprints.txt` |
| Dependence uncertainty, predictive allocation (USGS) | `dependence_uncertainty.py`, `usgs_pool.py`, `usgs_fit.py` | `dependence_uncertainty.txt`, `usgs_pool.txt` |
| Calibration by exact and composite likelihood | `likelihood_fit.py`, `likelihood_composite.py` | `likelihood_fit_fit.txt`, `likelihood_composite.txt` |
| Gate-level oracle; Qiskit circuits; noisy amplitude estimation | `gate_oracle.py`, `qiskit_circuit.py`, `quantum_qae.py` | `gate_oracle.txt`, `qiskit_circuit.txt`, `qae_results.txt` |
| Initial Amazon Braket test (proposal Sec 3.5) | `braket_local_test.py` | `braket_local_test.txt` |
| Fault-tolerant cost of QAE at the ideal constant pi (the proposal rescales by 2.22 to the measured constant, `qae_constant.txt`); older contagion crossover (QAE + IS at constant pi, superseded by `contagion_per_query.txt`, Annex A17) | `qae_real.py`, `qae_resources.py`, `rare_event.py` | `qae_real.txt`, `qae_resources_n12.txt` |
| What sharing means for the bond, brief's five scenarios: chance both are paid, joint exhaustion, pooled 99.5% TVaR against the sum of standalone TVaRs (capital saved by pooling) (proposal p. 7) | `bond_decisions.py` | `bond_decisions.txt` |
| The brief's two-peril model scaled to n countries: regional sharing to 100 countries, all-pairs to 8 (proposal 2.2, Annex A12) | `two_peril_scaling.py` | `two_peril_scaling.txt` |
| Adaptive estimator (IQAE) on all 25 cells and base budgets (Annex A13) | `quantum_iqae25.py` | `quantum_iqae25.txt` |
| Quantum resources as countries grow: structure-based loader, qubits and T per Grover step, break-even probability against a fair event simulator (Annex A13) | `quantum_scaling.py` | `quantum_scaling.txt` |
| Measured cost constant of amplitude estimation (C = 7.0 for IQAE vs ideal pi) and fault-tolerant times rescaled to it (proposal Table 7, Figure 6) | `qae_constant.py` | `qae_constant.txt` |
| Importance-sampled QAE (brief's own importance-sampling proposal loaded, weight in the payoff) on all 25 cells: wins 25 of 25 (MLAE), 21 + 4 ties (IQAE) against the brief's four samplers (Annex A14) | `quantum_is25.py` | `quantum_is25.txt` |
| Importance-sampled QAE with the normaliser W bounded WITHOUT the exact pass (annual law, uncapped payouts, Chernoff decoupling of the years): amplitude 1.0-5.6x plain loading; MLAE 20 wins, 5 ties (the headline), IQAE 21 wins, 4 ties (three IQAE ties hide 2-9x worse point errors) against the brief's four (Annex A14) | `quantum_is25_bound.py` | `quantum_is25_bound.txt` |
| Loader and importance weight built from gates (Mottonen multiplexors, X/CX/Toffoli running capped states), all 25 cells, verified on all 10^6 paths against the ideal operator; gate counts and T for the direct build (Annex A14) | `gate_is_weight.py` | `gate_is_weight.txt` |
| W'-bounded importance-sampled QAE against the stronger power-tilted baselines, interval rule; base-scenario 4k/65k rows (Annex A14) | `strong_classical_tally_bound.py` | `strong_classical_tally_bound.txt` |
| Full-depth circuit simulation: the 25-cell tallies above (plain MLAE, plain IQAE, importance-sampled) rerun with every shot drawn from the circuits' statevector at its depth (8-qubit transpiled circuits to k = 2,047; 22-qubit importance-sampled circuit to k = 511): every number reproduced, circuit = law to 6e-11 / 2e-13 | `full_depth_circuits.py` | `full_depth_plain_mlae.txt`, `full_depth_plain_iqae.txt`, `full_depth_is.txt` |
| Stronger classical baselines for the 25 cells: best of the brief's four and power-tilted importance sampling (g up to 12, chosen per cell after the fact) against importance-sampled QAE: IQAE 20 wins / 5 ties; MLAE 23 wins / 2 ties with its intervals recovered by replaying the same random stream (Annex A14) | `strong_classical.py`, `quantum_is25_mlae_ci.py`, `strong_classical_tally.py` | `strong_classical.txt`, `quantum_is25_mlae_ci.txt`, `strong_classical_tally.txt` |
| Accuracy per query as the pool grows (brief's two-peril model, regional sharing 2-100 countries, all-pairs 2-8): QAE (plain or importance-sampled loading, exact amplitudes and W) against plain and best tilted event simulation (exact relative variance) at 16,384 queries (Annex A16) | `qae_scaling_per_query.py` | `qae_scaling_per_query.txt` |
| Conditional Monte Carlo on shared-event counts (tilted; A8) for the same pools and targets: relative variance per draw from 4,000 draws per tilt, against quantum over the 18 distinct cells: MLAE 0 wins / 2 ties / 16 losses, IQAE 2 / 6 / 10 (Annex A16) | `cmc_scaling.py`, `a16_tally.py` | `cmc_scaling.txt`, `a16_tally.txt` |
| Variance-based quantum mean estimation on the conditional value, emulated (Montanaro's dyadic pieces at exact amplitudes, measured constant C = 6.96 per Grover step = 2 queries, optimal query split, sigma known): 1.1-3.1x more accurate per query than conditional MC, shrinking with pool size (Annex A16) | `qme_emulation.py` | `qme_emulation.txt` |
| T cost per query of the oracle that computes the conditional value (convolution over members, 24- or 32-bit), against a plain Grover step: 160-4,300x for 2-100 countries (construction estimate; Annex A16) | `qme_oracle_cost.py` | `qme_oracle_cost.txt` |
| Contagion per-query test: random-network contagion 6-12 countries, crude MC and cross-entropy IS against plain QAE and a quantum mean estimator on the IS value (emulated), budgets 16,384 and 1,048,576; likelihood-ratio oracle cost; wall-clock to 1% (Annex A17) | `contagion_per_query.py` | `contagion_per_query.txt` |
| One machine end to end for the bond: measured constant, synthesis budget over the deepest circuit, Litinski (2019) factories, surface-code data qubits (Annex A18) | `ft_end_to_end.py` | `ft_end_to_end.txt` |
| T-depth limit on the bond's fault-tolerant time at the MLAE constant: loader and oracle T layers per iterate, single-instance time at 1, 10 and 27 us per T layer, parallel copies (factories do not multiply) (Annex A18) | `ft_tdepth.py` | `ft_tdepth.txt` |
| Deepest single circuit under the MLAE schedule (>= 64 shots per depth) at +-10% and +-1%, against AWS's planned 10^6-operation machine (proposal Table 5, p. 10 callout) | `deepest_circuit.py` | `deepest_circuit.txt` |
| Extra gate cost of the importance weight per Grover step, and its two-qubit gate count under noise (construction estimate, Annex A14) | `qae_is_cost.py` | `qae_is_cost.txt` |
| Importance weight factorised into four bounded rotations (max-product tables), verified on all 10^6 paths; cost of a direct build (Annex A14) | `is_weight_check.py` | `is_weight_check.txt` |
| Controls for importance-sampled QAE: classical IS with the same tilt (and a stronger one); W from a max-product pass vs enumeration (Annex A14) | `is_control.py` | `is_control.txt` |
| Physical-qubit estimate (surface code, rule of thumb, no factories; Annex A10; the Table 7 note's end-to-end figures with factories are in `ft_end_to_end.txt`) | `physical_qubits.py` | `physical_qubits.txt` |
| Brief's importance sampler: time for all five ADB targets to 1% (proposal Figure 6) | `is_time.py` | `is_time.txt` |
| Quantum accuracy per query, base scenario, noisy columns and circuit checks (proposal Table 6) | `quantum_per_query.py` | `quantum_per_query.txt` |
| Quantum accuracy per query on all 25 benchmark cells, 500 repeats both sides, 95% intervals, schedule sensitivity (proposal Table 6 noise-free columns, Annex A11) | `quantum_per_query25.py` | `quantum_per_query25.txt` |
| Exact methods on a symmetric pool (Sundt, FFT, lumped chain, tensor network) | `symmetric_baselines.py`, `lumped_exact.py`, `exact_baselines.py`, `tn_mps.py`, `tn_full.py` | `symmetric_baselines.txt`, `retime_idle.txt` |

Reading notes:
- `adb_check.txt`: each cell is `ours/brief (relative difference)`, targets in the brief's order (E[L], P(both pay), P(L > 80m), E[(L - 80m)+], P(both exhausted)). Every difference is within the rounding of the value printed in the brief (for example 3.1633e-05 against a printed 3.2e-05).
- Queries in `qiskit_circuit.txt` and `braket_local_test.txt` count calls of the payout oracle: a circuit with k Grover repetitions costs 2k + 1 per shot.
- `india_condmc_main.txt` line 3 prints `nan` for the allocation range because some units have zero reference allocation; the per-unit allocations are in `india_hybrid.txt`. `us_analysis.txt` line 1 prints `nan` widths because the US set is too wide to plan; its widths are in `us_width.txt`.
- Headline quantum scripts (`quantum_per_query25.py`, `quantum_iqae25.py`, `quantum_is25_bound.py`, `gate_is_weight.py`, `full_depth_*.py`) each take several minutes or more on one laptop core; `run_demo.py` prints their saved results.
- India, neighbourhood shocks, caps 4: the exact time in the proposal (4.1 s) is from `india_exact4.txt`, which uses the better elimination order; `qae_real.txt` used the earlier order (8.7 s). The values agree.

Long runs: `caffeinate -i nohup python3 <script> > out.txt 2>&1 &`. The full 220-pool benchmark takes hours.
Timings must be run on an otherwise idle machine.

## Data (public sources; see each source's terms)

| Folder | Source | Licence / terms |
| --- | --- | --- |
| `data/usgs/` | USGS ComCat earthquake catalogue (M ≥ 5, 1973–2025): Central Asia; India region 6–38°N 68–98°E | US public domain |
| `data/india/` | geoBoundaries India ADM1 (states) and ADM2 (districts), simplified | ADM1 CC BY 2.5 IN (DataMeet/ECI); ADM2 ODbL |
| `data/philippines/` | geoBoundaries Philippines ADM2 (provinces), simplified | CC BY 3.0 IGO |
| `data/noaa/` | NOAA NHC HURDAT2 Atlantic best tracks 1851–2025 | US public domain |
| `data/census/` | US Census Bureau 2024 county gazetteer | US public domain |
| not included | Dartmouth Flood Observatory, Global Active Archive of Large Flood Events (G. R. Brakenridge), India records. To rerun `flood_footprints.py`, download the India records (GeoJSON) from the archive or its public ArcGIS feature service (`Global_Archive_of_large_flood_events`) and save as `data/floods/dfo_india.geojson`; the result is in `flood_footprints.txt` | free for scholarly research and education |
| not included (115 MB) | IBTrACS v04r01 western Pacific: `ibtracs.WP.list.v04r01.csv` from https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ → save as `data/ibtracs/ibtracs.WP.list.v04r01.csv` | NOAA, public domain |

The derived event-loss tables (`india_elt*.npz`, `phl_elt.npz`, `us_elt*.npz`) are included, so the analyses run without
rebuilding the catalogues.

## Third-party data and attribution

Redistributed here for evaluation, under each source's terms:
- USGS ComCat earthquake catalogue (public domain; U.S. Geological Survey, Earthquake Hazards Program).
- NOAA HURDAT2 Atlantic hurricane database (public domain; Landsea & Franklin 2013, Mon. Wea. Rev. 141, 3576-3592).
- US Census Bureau 2024 county gazetteer (public domain).
- geoBoundaries (Runfola et al. 2020, PLoS ONE 15(4), e0231866): India ADM1, CC BY 2.5 IN (DataMeet / Election
  Commission of India); India ADM2, ODbL 1.0 (derived data remain under ODbL); Philippines ADM2, CC BY 3.0 IGO
  (NAMRIA / PSA / OCHA). Boundaries are as published by geoBoundaries and do not imply any position on borders.
- IBTrACS v04r01 (Knapp et al. 2010, BAMS 91, 363-376): not included; `phl_elt.npz` is derived from it.
- Dartmouth Flood Observatory archive: not included; only the summary `flood_footprints.txt` (scholarly research use).

`archive/` holds earlier, superseded runs that the proposal does not cite.

## Disclosure of AI tools

The team used Anthropic's Claude (Claude Code, the Claude Opus models) as a coding and research assistant. It helped with
writing and refactoring code, literature search through OpenAlex, Crossref and arXiv, drafting text, and simulated referee
reviews of the manuscripts. Every result in this package was produced by running the scripts here; the outputs are saved
alongside them. The team checked the numbers in the proposal against those outputs and is responsible for all content.

## Status and honest limits

- **Exact computation pays only where each event pays a few neighbouring units.** At realistic triggers, real sub-national
  event sets (Indian earthquakes, Philippine typhoons, US hurricanes, Indian floods) have footprints far too wide; there
  simulation is the right method.
- **Quantum.** Noise-free, QAE is more accurate per query than the brief's best sampler in 16 of 25 cells with plain loading (`quantum_per_query25.txt`)
  and in 25 of 25 with importance-sampled loading and the exact W (`quantum_is25.txt`), with every shot drawn from the circuits' statevector at full depth
  (`full_depth_*.txt`). Headline: with W bounded without the exact pass and the loader and weight built from gates (verified on all 10^6 paths, `gate_is_weight.txt`; the weight's angles use max-product tables on the bond's 100-state lattice), MLAE 20 wins, 5 ties (`quantum_is25_bound.txt`); 16 wins, 8 ties, 1 loss against power-tilted samplers (`strong_classical_tally_bound.txt`).
  As the pool grows, the edge over tilted event simulation narrows (to under 2x, with one loss, at 100 countries); conditional Monte Carlo on shared-event counts beats quantum almost everywhere (IQAE 2 wins, 6 ties, 10 losses over 18 distinct cells; `qae_scaling_per_query.txt`, `cmc_scaling.txt`); a variance-based quantum estimator on the conditional value is only 1.1-3.1x better per query and its oracle costs 160-4,300x a plain step (`qme_emulation.txt`, `qme_oracle_cost.txt`), so Phase 2 tests contagion: there an emulated quantum mean estimator could beat cross-entropy importance sampling 7.5-12.7x per query at 10^6 queries and overtake one core near 12 countries at 1e8 T/s on a 1e-14 target, emulated, with T-depth not modelled (`contagion_per_query.txt`). Under noise (10⁻³ or 10⁻⁴) it loses everywhere. A wall-clock advantage needs fault-tolerant hardware and very rare targets.

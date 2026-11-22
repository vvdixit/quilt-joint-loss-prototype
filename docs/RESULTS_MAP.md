# Results map: claim → script → saved output

Every result in the proposal, with the script that produces it and the saved output it comes from. Run scripts from the repository root. The step guides (`docs/1_…` to `docs/7_…`) explain each group in plain words.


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
| Dependence uncertainty, predictive allocation (USGS) | `dependence_uncertainty.py`, `usgs_pool.py` (pass trigger `4.60` for `usgs_pool.txt`; none for the 3.9% calibration, `usgs_pool_t039.txt`), `usgs_fit.py` | `dependence_uncertainty.txt`, `usgs_pool.txt` |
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

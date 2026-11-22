# Quilt: exact and quantum joint-loss computation for disaster risk pools

**Team Quilt (QUantum-Inspired Loss Tensors), UNSW Sydney (rCITI).** Prototype for the ADB Quantum Innovation Challenge:
Joint-Loss Modelling for Disaster Risk Financing (Kyrgyz Republic–Tajikistan disaster relief bond).

> **Confidential, for evaluation only.** Several scripts and outputs (among them `adb_model.py`, `adb_check.py` and
> `adb_check.txt`) use model parameters and reference values from the Challenge brief, which is covered by the Challenge
> non-disclosure terms. See `LICENSE.txt`: provided to ADB and its Challenge partners for evaluation only; not for
> redistribution.

## What this repository does, in one minute

A disaster bond or risk pool pays each member when its own trigger is met. Pricing it, and sharing its capital fairly,
depends on the rare years when several members are hit together. Those numbers are usually estimated by simulation, which
needs many runs to see rare joint losses, and the number of joint outcomes multiplies with every member added.

This repository does three things:

1. **Computes the answers exactly** where that is possible, with a quantum-inspired solver (exact calculation organised as a
   tensor network). It reproduces all 25 ADB reference values in about 2 ms per scenario and gives every member's share of
   the pool's capital.
2. **Shows when simulation is the better tool**, on 220 synthetic pools and real event sets from public data.
3. **Tests what quantum amplitude estimation adds**: circuits built gate by gate, checked against the exact answers,
   compared with the brief's own samplers for the same number of runs, and costed for future error-corrected hardware.

Every number in the proposal comes from a saved output of a script here ([docs/RESULTS_MAP.md](docs/RESULTS_MAP.md)).

## Start here: a guided walkthrough

Read the steps in order; each page says what question it answers, explains the idea in plain words, gives the commands to
run, shows what you should see, and states the limits. Unfamiliar terms are in the [glossary](docs/GLOSSARY.md).

| Step | Guide | Question it answers |
| --- | --- | --- |
| 1 | [The bond and the benchmark](docs/1_model_and_benchmark.md) | What is the ADB model, and do we reproduce its 25 reference values? How good are the brief's samplers? |
| 2 | [The exact solver](docs/2_exact_solver.md) | How can the joint loss be computed exactly, and how far does that scale? |
| 3 | [Exact or simulate?](docs/3_exact_vs_simulation.md) | When is exact computation faster or more useful than good simulation? |
| 4 | [Real event sets](docs/4_real_event_sets.md) | What happens on real pools built from public hazard data? |
| 5 | [Quantum circuits](docs/5_quantum_circuits.md) | What circuits did we build, how were they checked, and what does noise do? |
| 6 | [Accuracy per query](docs/6_accuracy_per_query.md) | For the same number of runs, is quantum more accurate than the brief's samplers? |
| 7 | [Scaling and resources](docs/7_scaling_and_resources.md) | How do quantum resources grow with countries, and what would a real machine need? |

**Fastest check (about 10 seconds):** `python3 run_demo.py` reproduces the 25 reference values, runs the brief's four
samplers live, checks an 8-qubit circuit (if Qiskit is installed) and prints the headline results from the saved outputs.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy 2.5.4, scipy 1.18.1: everything except the circuit scripts
pip install -r requirements-quantum.txt  # optional: qiskit 2.6.2, qiskit-aer 0.18.2, amazon-braket-sdk 1.128.1
```

Use Python 3.12.2 with `requirements.txt` (`.venv`); every saved output reproduces there, apart from measured timings, the last digit of round-off-sized differences (about 1e-15), (they vary with machine load, up to about 3×, and break-even probabilities computed from them shift with their square) and the unseeded Braket shots in `braket_local_test.txt` (a rerun gave 2.0% where the saved run shows 1.1%). A few early outputs were first produced with Python 3.9.6 and give the same numbers;
`scaling_n.py` needs Python 3.12 or later. Run scripts from inside this folder (`run_demo.py` works from anywhere). Scripts that read the raw downloads in `data/` directly are run with `python3 -I`, as their rows below show; scripts that read the derived `.npz` tables import local modules and are run without `-I`.

## Quick start (minutes)

Scripts print to the screen. To check a result against the saved output without overwriting it, pipe it to `diff`,
for example `python3 adb_check.py | diff - adb_check.txt` (timings will differ).

| Command | What it shows | Saved output to compare | Time |
| --- | --- | --- | --- |
| `python3 run_demo.py` | one-command demo: 25 values checked to the brief's precision, the brief's samplers run live, live 8-qubit circuit check (needs Qiskit), headline results from saved outputs | screen | under a minute (about 10 s warm) |
| `python3 adb_check.py` | all 25 ADB reference values (5 targets × 5 scenarios), exact | `adb_check.txt` | seconds (a few ms per scenario) |
| `python3 brief_samplers.py` | the brief's four samplers (Monte Carlo, Sobol, stratified, importance) at 4,096 / 16,384 / 65,536 paths, 500 repeats, same seeds as the quantum comparison (proposal Table 1; Table 6 sampler columns) | `brief_samplers.txt` | 2 min |
| `python3 complexity.py` | exact pass against dense matrix exponentiation on random pools | `complexity_validate.txt` | minutes |
| `python3 gate_oracle.py` | gate-level payout oracle, checked on all 10⁶ paths | `gate_oracle.txt` | 10 s |
| `python3 qiskit_circuit.py` | Qiskit circuits, transpiled gate counts, noisy amplitude estimation | `qiskit_circuit.txt` | about 20 min |
| `python3 braket_local_test.py` | The coarse 8-qubit joint-attachment circuits of `qiskit_circuit.py` Part 2 (not the five-target circuits of `quantum_per_query.py`) rebuilt in the Amazon Braket SDK, sampled shots on Braket local simulators (noise-free and noisy) | `braket_local_test.txt` | about 5 min |
| `python3 -I qae_real.py data/usgs/usgs_centralasia_M5_1973_2025.csv data/india/geoBoundaries-IND-ADM1_simplified.geojson` | fault-tolerant QAE cost on the bond, event set and India | `qae_real.txt` | 2 min |
| `python3 practice_error.py` | error of simulated regional allocations at practical run lengths | `practice_error.txt` | seconds |

Example (run from inside this folder, e.g. `python3 -`): one exact pass on a 100-region coast pool, with every member's share:

```python
from complexity import tw_alloc; from allocation_benchmark2 import make
from chain_order import best_representation; from hetero_benchmark import tail_measures
pool = make("coast", "strong", "100", 100); obj, kind, _ = best_representation(pool)
p, w, info = tw_alloc(obj, order="minfill", chunk="auto"); v, tvar, alloc = tail_measures(p, w)   # a few seconds
print(tvar, sum(alloc))   # TVaR and the members' shares, which add up to it
```

## What is where

Scripts sit at the top level so that they import one another directly; outputs sit next to the script that writes them
(`name.py` → `name.txt`). The files fall into these groups:

| Group | Main files | Guide |
| --- | --- | --- |
| ADB model and benchmark | `adb_model.py`, `adb_check.py`, `brief_samplers.py`, `bond_decisions.py`, `run_demo.py` | Step 1 |
| Exact solver | `complexity.py` (`tw_alloc`), `chain_order.py`, `tree_combine.py`, `sensitivity_exact.py`, `two_peril_scaling.py` | Step 2 |
| Exact against simulation | `allocation_benchmark3*.py`, `mc_baselines.py`, `bench3/`, `breakeven_*.py`, `practice_error.py`, `bench_large.py`, `hybrid*.py` | Step 3 |
| Real event sets | `event_set*.py`, `india_*.py`, `phl_*.py`, `us_*.py`, `usgs_*.py`, `dependence_uncertainty.py`, `data/` | Step 4 |
| Quantum circuits | `gate_oracle.py`, `qiskit_circuit.py`, `quantum_per_query.py`, `braket_local_test.py`, `deepest_circuit.py` | Step 5 |
| Accuracy per query | `quantum_per_query25.py`, `quantum_iqae25.py`, `quantum_is25*.py`, `gate_is_weight.py`, `strong_classical*.py`, `full_depth_circuits.py` | Step 6 |
| Scaling and resources | `quantum_scaling.py`, `qae_scaling_per_query.py`, `cmc_scaling.py`, `qme_*.py`, `contagion_per_query.py`, `qae_constant.py`, `qae_real.py`, `ft_*.py` | Step 7 |
| Reference material | `docs/` (guides, glossary, results map), `archive/` (superseded runs, not cited), `LICENSE.txt`, `requirements*.txt` | |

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

## Where each Challenge request is answered (in the proposal)

The first page of the technical annex (proposal PDF, page 15) maps every evaluation criterion and briefing request to its page. In short:
one-to-one benchmark, Table 1 (all 25 values; the brief's four samplers re-implemented) · accuracy per query, Table 6 and Annex A11, A13, A14
(importance-sampled loading, gate-built weight: 20 wins, 5 ties; classical controls) · contagion, Annex A17 · end-to-end machine, Annex A18 · scaling, Annex A12, A13, A15, A16 · credits and the 2028 machine,
Section 3.5 · risks with backups, Section 4 · spillover, p. 7 box · AI use, below. The official benchmark repository was requested from
the organisers and had not arrived at submission.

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

## Honest limits

- **Exact computation pays only where each event pays a few neighbouring members.** Real sub-national event sets at
  realistic triggers (Indian earthquakes, Philippine typhoons, US hurricanes, Indian floods) have footprints far too wide;
  there simulation is the right method and the exact solver is the reference that checks it.
- **Quantum results are noise-free simulations.** Importance-sampled amplitude estimation beats the brief's best sampler
  in 20 of 25 cells and ties 5 (`quantum_is25_bound.txt`); the importance weight's rotation angles still come from the
  bond's 100-state table. Conditional Monte Carlo beats quantum per run on this model class; under today's noise quantum
  loses everywhere; for the bond, even error-corrected machines would be slower in wall-clock time. Phase 2 tests
  contagion, where no such classical shortcut exists.
- **No quantum hardware was used.** The official benchmark repository had not reached us at submission.

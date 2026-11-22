# Step 5 · Quantum circuits: oracle, gate counts, noise and hardware fit

**Question this step answers:** can the bond's targets be written as real quantum circuits, how large are those
circuits, and what happens to their accuracy under realistic hardware noise?

**In plain words:** quantum amplitude estimation (QAE) estimates a probability. A *loading circuit* prepares all possible
three-year outcomes of the bond at once, each with its correct probability, and a *payout oracle* marks the outcomes a
target counts (for example "both countries exhausted"). Measuring the marked qubit gives "good" with probability equal to
the target: that probability is the *amplitude* to be estimated. Measuring straight away is no better than one Monte Carlo
draw. A *Grover step* (loader inverse, a reflection, loader, oracle) rotates the state, so after k steps the chance of "good"
is sin²((2k + 1)θ), where sin²θ is the target. Deeper circuits make this curve swing faster, and fitting it pins θ down
more sharply. One *query* is one application of the loading circuit or its inverse, the counterpart of one simulated path;
a shot after k Grover steps costs 2k + 1 queries. In principle the error falls as 1/queries instead of 1/√paths, a
quadratic saving per query. That needs deep, nearly error-free circuits, and it says nothing yet about wall-clock time.
Terms are defined in [GLOSSARY.md](GLOSSARY.md).

This step builds the circuits and measures their size and noise sensitivity. Whether the saving per query beats the
brief's samplers on all 25 cells is [Step 6](6_accuracy_per_query.md). No quantum hardware was used anywhere.

## Run it

From inside `quilt_prototype/` with the `.venv` active. Every script prints to the screen (the README's quick-start table
lists the `.txt` as output, but you must redirect it yourself); write to a new name and compare with the saved file.

NumPy only (no extra install):

```bash
python3 gate_oracle.py > my_gate_oracle.txt        # gate-level oracle checked on all 10^6 paths; about 5 s
python3 deepest_circuit.py > my_deepest.txt        # deepest circuit vs a 10^6-operation machine; instant
python3 quantum_qae.py > my_qae_results.txt        # the 21-qubit EMULATION (see below); about 1 min
```

Circuit scripts need the optional packages (Qiskit 2.6.2, Qiskit Aer 0.18.2, Amazon Braket SDK 1.128.1):

```bash
pip install -r requirements-quantum.txt
python3 qiskit_circuit.py > my_qiskit.txt          # Parts 1 and 2; about 20 min ('part2' as an argument runs Part 2 only)
python3 quantum_per_query.py > my_qpq.txt          # 8-qubit five-target circuits, noise-free and noisy; 20 min or more
python3 braket_local_test.py > my_braket.txt       # Braket local simulators, no AWS account; about 5 min
```

`gate_oracle.txt` and `deepest_circuit.txt` reproduce exactly. `quantum_qae.py` reproduces every value in `qae_results.txt`
that it still prints, but the script has changed since that file was saved: it adds a "max k" column, and its noise
sweep now runs 0, 1e-5, 1e-4, 1e-3, 1e-2 and 3e-2 (the saved file has 0 to 1e-3, including 1e-6).

## What you should see

**Gate-level payout oracle** (`gate_oracle.txt`). Three annual registers of 8 qubits hold each year's state of the two
countries; the oracle computes the capped three-year sums, the payout and the target's flag with X, CX and Toffoli (CCX)
gates, copies the flag and runs the computation backwards. It was checked on all 100³ = 1,000,000 valid paths: flag
correct, helper qubits returned clean, data unchanged, amplitude equal to the exact value.

| target | qubits | CCX | CX | depth | 2-qubit gates (CCX = 6 CX) | amplitude a |
| --- | --- | --- | --- | --- | --- | --- |
| joint attachment (both pay) | 52 | 141 | 192 | 260 | 1,038 | 4.413777e-02 |
| pool loss > USD 80m | 52 | 147 | 225 | 304 | 1,107 | 1.204672e-02 |
| both exhausted | 52 | 117 | 192 | 242 | 894 | 3.163305e-05 |

A full Grover step is at most 2,688–2,901 two-qubit gates before any optimisation (oracle + 3 loaders and inverses at
≤ 254 CX each + a 270-gate reflection).

**Qiskit, transpiled to {cx, rz, sx, x}** (`qiskit_circuit.txt`, Part 1). The loader matches the annual law on the
statevector to 2.0e-13. CX counts, all-to-all against IBM heavy-hex connectivity:

| block | all-to-all: qubits, CX | heavy-hex: qubits, CX |
| --- | --- | --- |
| loader, one annual register | 8, 58 | 8, 87 |
| Grover step, joint attachment | 47, 1,656 | 52, 4,488 |
| Grover step, pool loss > 80m | 52, 1,725 | 59, 4,876 |
| Grover step, both exhausted | 47, 1,508 | 52, 4,202 |

Heavy-hex routing costs about 2.7–2.8 times the CX of all-to-all. **Superseded lines:** the three indented "deepest
circuit for +-10% (k = 20 / 39 / 914)" lines assume one circuit at the ideal constant π; the note at the top of the file
says so. Use `deepest_circuit.txt` instead.

**Coarse 8-qubit joint-attachment circuit** (`qiskit_circuit.txt`, Part 2): one "attached" bit per country and year,
exact for this one target (amplitude matches to 4.4e-16); 29 / 120 / 211 / 302 CX for k = 0..3 all-to-all. Noise-free,
maximum-likelihood amplitude estimation (MLAE) gives 3.9% / 1.6% / 0.8% relative RMSE at 4,000 / 16,000 / 64,000 queries,
against plain Monte Carlo's 7.4% / 3.7% / 1.8%. With two-qubit error 10⁻³ the plain fit is biased by −29%; a noise-aware
fit gives 7.3% / 4.2% / 2.9%, a tie with Monte Carlo at 4,000 queries and a loss beyond. At 3 × 10⁻³ it is 11.3% / 7.8% /
6.5%; on heavy-hex at 10⁻³, 9.2% / 6.4% / 4.4%.

**Five-target 8-qubit circuits** (`quantum_per_query.txt`). A 7-qubit loader prepares the exact three-year law (100 states,
computed classically) and one Ry gate writes the payoff: 248 CX for the loader-and-payout circuit, 663 CX per Grover step,
sin² law checked on the statevector to ≤ 6.4e-14. Noise-free MLAE at 16,384 queries: 0.5% (E[L]), 0.5% (both pay),
1.1% (loss > 80m), 2.1% (excess over 80m), 20.8% (both exhausted). Under noise (Aer density matrix, 16,384 queries, 100
repeats), the noise-aware fit gives:

| two-qubit error | four targets other than exhaustion | both exhausted |
| --- | --- | --- |
| 10⁻³ | 8.8% to 82.2% | 1,341% to 1,575% |
| 10⁻⁴ | 2.2% to 32.4% | 416% to 790% |

The best of the brief's four samplers at 16,384 paths (`brief_samplers.txt`) reaches 0.2%, 1.7%, 2.6%, 2.9% and 26.9%,
so **quantum loses on every target at both noise levels**.

**Amazon Braket, local simulators** (`braket_local_test.txt`): the Part 2 circuits (not the five-target ones) rebuilt gate
by gate; exact probabilities match the ideal ones to six digits. Noise-free MLAE, 20 runs: 3.0% at 4,000 queries and 1.1%
at 16,000 (Monte Carlo 7.4%, 3.7%). The shots are **unseeded**: a rerun gave 2.0% where the saved file shows 1.1%. At 10⁻³
noise the plain fit is biased by −32%; noise-aware 9.7% / 4.2%.

**`quantum_qae.py` is an emulation** (`qae_results.txt`): three 7-qubit registers (21 qubits) with an *ideal* phase
oracle (a classical mask that flips the sign of marked paths), not the gate-level oracle above. Part A checks the sin² law
for k = 0..5 on the statevector (to ≤ 2.3e-15); Part B samples IQAE's shots from the known amplitude law, and its noise
sweep is a simple per-step depolarising model. Treat its interval half-widths as simulated, not guaranteed.

**Deepest circuit against a planned 10⁶-operation machine** (`deepest_circuit.txt`; MLAE constant C = 10.06; an
operation = a two-qubit gate or a T gate of the deepest circuit; the machine size is AWS's planned early error-corrected
device as stated in `deepest_circuit.py`):

| target, precision | deepest k | 2-qubit gates | T gates | 10⁶ operations |
| --- | --- | --- | --- | --- |
| joint attachment, ±10% | 2 | 4.1e3 | 7.5e4 | fits |
| joint attachment, ±1% | 32 | 5.4e4 | 9.7e5 | exceeds (just over) |
| pool loss > 80m, ±10% | 4 | 7.8e3 | 1.4e5 | fits |
| pool loss > 80m, ±1% | 64 | 1.1e5 | 2e6 | exceeds |
| joint exhaustion, ±10% | 128 | 1.9e5 | 5e6 | exceeds |
| joint exhaustion, ±1% | 1,024 | 1.5e6 | 4e7 | exceeds |

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `gate_oracle.py` | `gate_oracle.txt` | X / CX / CCX payout oracle, 52 qubits, checked on all 10⁶ paths |
| `qiskit_circuit.py` | `qiskit_circuit.txt` | Part 1 transpiled counts; Part 2 coarse circuit with Aer noise |
| `quantum_per_query.py` | `quantum_per_query.txt` | 8-qubit five-target circuits; noise-free and noisy accuracy |
| `braket_local_test.py` | `braket_local_test.txt` | Part 2 circuits on Braket local simulators |
| `quantum_qae.py` | `qae_results.txt` | emulation with an ideal phase oracle; IQAE from the exact amplitude |
| `deepest_circuit.py` | `deepest_circuit.txt` | deepest single circuit per target and precision |

## Caveats

- No quantum hardware was run. Noise is a depolarising gate model plus readout error, simpler than real devices.
- The 52-qubit circuit was never simulated as a whole: the oracle was checked classically on every path and the loader on
  its own statevector.
- The five-target circuits load the exact three-year law, so they test the estimation step, not the model. They are
  small because that law (100 states) was computed classically first.
- In `quantum_per_query.txt` the "plain MC" and "best of brief four" columns were read from an earlier 100-repeat
  `brief_samplers.txt`; a rerun reads the current 500-repeat file and prints slightly different classical columns (for
  example best sampler on exhaustion 26.9% instead of 23.4%). Step 6 compares both sides at 500 repeats.
- Monte Carlo "at equal queries" in Part 2 and Braket is plain simulation; the brief's best sampler is stronger.
- The plain (not noise-aware) noisy MLAE figures swing from 3.1% to over 50,000%; do not read them as accuracy.
- A saving per query is not a saving in time: fault-tolerant cost and run time are in the resource scripts of the
  README results map.

## Next

[Step 6 · Accuracy per query](6_accuracy_per_query.md)

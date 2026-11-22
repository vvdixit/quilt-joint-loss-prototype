"""One-command demo (under a minute; about 10 s once warm): python3 run_demo.py
1. The 25 ADB reference values, exact, checked against the brief's printed precision.
2. The brief's four samplers at 16,384 paths on the base scenario (live, 20 repeats) against the exact values.
3. A live quantum check (needs Qiskit): the 8-qubit circuit for 'both pay' built and simulated, then estimated from its own shots.
4. Headline results read from saved outputs (each line names its file)."""
import math, time, os, re
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from anywhere
import numpy as np
from adb_model import SCENARIOS, REFERENCE, TARGET_NAMES, PathSampler, term_distribution, annual_state_distribution, targets_from_distribution

def sig(x):  # significant digits of a printed reference value
    m = re.sub(r"[eE].*", "", repr(float(x))).replace("-", "").replace(".", "").lstrip("0").rstrip("0")
    return max(len(m), 1)

print("1. ADB benchmark: exact values against the brief (rounded to the brief's printed digits)")
ok = 0
for name, sc in SCENARIOS.items():
    t0 = time.perf_counter(); est = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc); ms = 1e3 * (time.perf_counter() - t0)
    cells = []
    for e, r in zip(est, REFERENCE[name]):
        d = sig(r); match = float(f"{e:.{d - 1}e}") == float(f"{r:.{d - 1}e}") or abs(e / r - 1) < 0.5 * 10 ** (1 - d) * 1.0001
        ok += match; cells.append(f"{e:.5g} ({'ok' if match else 'DIFF'})")
    print(f"   {name:17s} {ms:5.1f} ms  " + "  ".join(cells))
print(f"   {ok} of 25 match the brief to its printed precision\n")

print("2. The brief's samplers, 16,384 paths, 20 repeats (live, so noisy; proposal Table 1 uses 500): relative RMSE against the exact value")
sc = SCENARIOS["adb-base"]; exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
print("   " + f"{'':12s}" + "".join(f"{t:>20s}" for t in TARGET_NAMES))
for nm in ("monte_carlo", "sobol", "stratified", "importance"):
    est = []
    for r in range(20):
        e = getattr(PathSampler(sc, seed=r), nm)(2 ** 14); est.append(e[0] if nm == "sobol" else e)
    rm = np.sqrt(((np.array(est) - exact) ** 2).mean(0)) / exact
    print(f"   {nm:12s}" + "".join(f"{100 * v:19.1f}%" for v in rm))
print("   exact: zero sampling error on every target\n")

print("3. Live quantum check (base scenario, P(both pay)): circuit built, simulated, estimated")
try:
    import importlib.util, sys, pathlib
    t0 = time.perf_counter(); sys.argv = ["run_demo", "plain-mlae"]
    spec = importlib.util.spec_from_file_location("fdc", "full_depth_circuits.py"); src = pathlib.Path("full_depth_circuits.py").read_text()
    ns = {}; exec(src.split('print(f"# full-depth')[0], ns)
    pr, a = ns["plain_probs"](sc, 1, kmax=32); th = math.asin(math.sqrt(a))
    dev = max(abs(pr[k] - math.sin((2 * k + 1) * th) ** 2) for k in range(33))
    print(f"   8-qubit circuit transpiled and simulated at depths k = 0..32: max |P(good) - sin^2((2k+1) theta)| = {dev:.1e}  ({time.perf_counter() - t0:.1f} s)")
    GRID = np.linspace(1e-6, math.pi / 2 - 1e-6, 20001); ks = [0, 1, 2, 4, 8, 16, 32]; shots = 16384 // sum(2 * k + 1 for k in ks)
    rng = np.random.default_rng(1); est = []
    for r in range(100):
        h = [rng.binomial(shots, pr[k]) for k in ks]; ll = np.zeros_like(GRID)
        for hh, k in zip(h, ks):
            q = np.clip(np.sin((2 * k + 1) * GRID) ** 2, 1e-300, 1 - 1e-16); ll += hh * np.log(q) + (shots - hh) * np.log1p(-q)
        est.append(math.sin(GRID[int(np.argmax(ll))]) ** 2)
    print(f"   amplitude estimation from the circuit's own shots, {shots * sum(2 * k + 1 for k in ks):,} queries, 100 repeats: "
          f"relative RMSE {100 * math.sqrt(np.mean((np.array(est) / a - 1) ** 2)):.1f}%  (compare the samplers' 'both pay' column above)\n")
except ImportError as e:
    print(f"   skipped: {e} (install qiskit to run it)\n")

print("4. Headline results from saved outputs")
def grab(f, pat, n=3):
    if not os.path.exists(f): return [f"   ({f} not found)"]
    return ["   " + l.rstrip() for l in open(f) if re.search(pat, l)][:n]
for title, f, pat, n in [
    ("Quantum accuracy per query, all 25 cells at 16,384 queries, 500 repeats (quantum_per_query25.txt; proposal Table 6, Annex A11)", "quantum_per_query25.txt", r"^\s+adb-\S+\s+(E\[|P\()|tally", 26),
    ("Adaptive estimator IQAE on the same 25 cells (quantum_iqae25.txt; Annex A13)", "quantum_iqae25.txt", r"tally", 1),
    ("Importance-sampled QAE on the 25 cells, with the EXACT normaliser W (quantum_is25.txt; Annex A14)", "quantum_is25.txt", r"tally", 1),
    ("... with the normaliser bounded WITHOUT the exact pass: the proposal's headline, MLAE 20 wins / 5 ties (quantum_is25_bound.txt; Annex A14)", "quantum_is25_bound.txt", r"tally", 1),
    ("... the same loader and weight built from gates, all 25 cells, checked on all 10^6 paths (gate_is_weight.txt)", "gate_is_weight.txt", r"^running|^worst|^gate counts", 3),
    ("... and against stronger power-tilted samplers (strong_classical_tally_bound.txt)", "strong_classical_tally_bound.txt", r"tally", 1),
    ("Importance-sampled tallies, EXACT W, with every shot drawn from the circuits' statevector (full_depth_is.txt: 25 cells at 16k, then the base scenario at 4k/65k)", "full_depth_is.txt", r"tally|# circuits", 3),
    ("Stronger classical baselines on the 25 cells: power-tilted importance sampling (strong_classical_tally.txt; Annex A14)", "strong_classical_tally.txt", r"tally", 1),
    ("Accuracy per query as countries grow, against tilted event simulation, all 20 rows (qae_scaling_per_query.txt; Annex A16 counts 18 distinct cells)", "qae_scaling_per_query.txt", r"^tally", 1),
    ("... and against conditional Monte Carlo on shared-event counts, the strongest classical sampler here, all 20 rows (cmc_scaling.txt; Annex A16)", "cmc_scaling.txt", r"^sharing|^(regional|all-pairs)|^tally", 22),
    ("A16 tallies over the 18 distinct cells (a16_tally.txt)", "a16_tally.txt", r"against", 2),
    ("Variance-based quantum mean estimation on the conditional value, emulated against conditional MC (qme_emulation.txt; Annex A16)", "qme_emulation.txt", r"^C = ", 2),
    ("... and the T cost of its oracle per query against a plain Grover step (qme_oracle_cost.txt)", "qme_oracle_cost.txt", r"^\s+n\s|^\s+(5|10)\s.*\|\s+24\s", 3),
    ("Contagion, the Phase 2 test: CE-IS against plain QAE and a quantum mean estimator on the IS value, emulated (contagion_per_query.txt; Annex A17)", "contagion_per_query.txt", r"^\s+\d+ (all|half)|better in|delta   1%", 18),
    ("The bond end to end: factories, synthesis budget, physical qubits (ft_end_to_end.txt; Annex A18)", "ft_end_to_end.txt", r"^case|^all five targets", 4),
    ("... and the T-depth limit of one instance (ft_tdepth.txt)", "ft_tdepth.txt", r"^all five|us per T layer|^about 128", 5),
    ("Deepest single circuit against AWS's planned 10^6-operation machine (deepest_circuit.txt)", "deepest_circuit.txt", r"10%", 3),
    ("Quantum resources as countries grow (quantum_scaling.txt; Annex A13)", "quantum_scaling.txt", r"^(sharing|regional|all-pairs)", 13),
    ("Simulation error in members' shares at practical run lengths (practice_error.txt)", "practice_error.txt", r"^ALL 220 pools", 3),
    ("Central Asian event set, exact elimination (event_set_elim.txt; proposal Table 4) and model classes (event_set.txt)", "event_set_elim.txt", r"model A", 1),
    ("", "event_set.txt", r"B footprint|C one", 2),
    ("What sharing means for the bond: joint payment, exhaustion, pooled TVaR, capital saved by pooling (bond_decisions.txt)", "bond_decisions.txt", r"^scenario|^adb-", 6),
    ("Braket local-simulator run (braket_local_test.txt)", "braket_local_test.txt", r"1000 shots per k", 2),
]:
    if title: print(" " + title)
    [print(l.replace(" bits", " bits (log2 of the largest table)", 1)) for l in grab(f, pat, n)]

# Step 1 · The bond and the benchmark

**Question this step answers:** do we encode the ADB brief's model of the Kyrgyz Republic–Tajikistan bond correctly, and
how accurate are the brief's own four samplers on it?

**In plain words:** the bond covers two countries against two perils over a three-year term. Each country's earthquake
cover pays in four equal steps (a quarter of its earthquake limit each); once all four are paid it is *capped*, and further
earthquakes pay nothing. Each country's rain cover pays one fixed amount at most once in the term. Earthquake and rain
limits add up to the country's principal (USD 80m each, as in the target names). A country is *exhausted* when its full
principal has been paid. Some earthquakes and some rain events hit both countries at once (*shared* or common events);
that sharing is what makes joint losses more likely than independence would suggest. The brief defines five *scenarios*
(base, independent, common shock, rain stress, rain cover), which change how strongly the countries share events, how often
rain triggers, or how each principal is split between the two perils, and five *targets*: expected payout E[L], the
chance both countries are paid, the chance the pool loss L exceeds USD 80m, the expected excess over USD 80m, and the
chance both are exhausted. Five targets × five scenarios = the 25 benchmark *cells*.

Because payouts are capped and come in steps, a whole term has only 5 × 5 × 2 × 2 = 100 possible joint states (earthquake
steps per country, rain paid or not per country). We compute the exact probability of each, so the 25 values carry no
sampling error, and we use them to measure the error of the brief's samplers. Terms are defined in the
[glossary](GLOSSARY.md).

**How `adb_model.py` encodes it** (parameter values come from the brief and are not repeated here):

| Function | What it does |
| --- | --- |
| `compound_poisson_rates` | turns a country's annual chances of reaching each earthquake payout step into rates of events that move it 1, 2, 3 or 4 steps |
| `annual_eq_distribution` | a 25-state Markov chain on (Kyrgyz steps, Tajik steps) with own and shared earthquakes; the matrix exponential over one year gives the joint annual law |
| `annual_rain_distribution` | the 2 × 2 joint annual law of the two rain triggers, with a shared part |
| `annual_state_distribution` | the 100 annual states (earthquake and rain laws combined) |
| `term_distribution` | three years added together exactly, capped at four earthquake steps and one rain payout per country |
| `targets_from_distribution` | the five targets from the term law |
| `PathSampler` | the brief's four samplers, re-implemented: plain Monte Carlo over three annual states, scrambled Sobol points, stratification by the first year with a payout, importance sampling from a mixture of the true annual law and a loss-tilted one |

## Run it

From inside `quilt_prototype/`, with the `.venv` from the README active (Python 3.12.2, numpy, scipy). These scripts read
no files from `data/`, so plain `python3` is right. Each prints to the screen; to compare with a saved output, pipe it to
`diff` rather than redirecting over the saved file.

```bash
python3 adb_check.py                    # 25 values, ours/brief (relative difference); about 4 s including start-up
python3 adb_model.py                    # same check in readable units, plus the four samplers at 100,000 paths; about 2 s
python3 bond_decisions.py | diff - bond_decisions.txt    # what sharing means for the bond; about 2 s, prints nothing if identical
python3 brief_samplers.py | diff - brief_samplers.txt    # four samplers x 3 budgets x 500 repeats; 1-4 min, prints nothing if identical
```

`adb_check.py` reports its own compute time per scenario (best of five; 1.8–1.9 ms in `adb_check.txt`); timings vary with
machine load, the values do not. `python3 run_demo.py` (README) repeats the 25-value check and runs the samplers live.

## What you should see

**The 25 values** (`adb_check.txt`; each cell is `ours/brief (relative difference)`, targets in the order above). Our
base-scenario values are E[L] 1.0064e+07, P(both pay) 0.044138, P(L > 80m) 0.012047, E[(L − 80m)+] 2.8235e+05 and
P(both exhausted) 3.1633e-05. Every difference is within the rounding of the value printed in the brief: the largest are on
P(both exhausted), which the brief prints to one or two significant figures (−1.1e-02 in base, −1.9e-02 in independent);
on the other four targets no difference exceeds 5.7e-04. `adb_model.py` also prints the brief's two one-year checks
(the chance of no earthquake payout in either country, and of no payout of any kind, in one year); both match to the
printed digits.

**The brief's samplers at 16,384 paths** (`brief_samplers.txt`; relative root-mean-square error against the exact
values over 500 repeats, seeds 10,000 + r, the same seeds as the quantum comparison of Step 6):

| Sampler | E[L] | P(both pay) | P(L > 80m) | E[(L − 80m)+] | P(both exhausted) |
| --- | --- | --- | --- | --- | --- |
| Monte Carlo | 1.7% | 3.6% | 7.1% | 9.3% | 142.4% |
| Scrambled Sobol | 0.2% | 1.7% | 4.2% | 5.4% | 139.4% |
| Stratified | 0.6% | 1.9% | 3.7% | 5.0% | 77.7% |
| Importance | 0.8% | 2.4% | 2.6% | 2.9% | 26.9% |

The same file gives 4,096 and 65,536 paths. Errors fall roughly as one over the square root of the number of paths. The
joint-exhaustion target is the hard one: at 3.2 × 10⁻⁵, a run of 16,384 plain paths contains on average about half a path
in which both countries are exhausted, so most runs report zero. Even the best sampler (importance) is 26.9% off.

**What sharing means for the bond** (`bond_decisions.txt`, USD m, exact, three-year term):

| Scenario | E[L] | P(both paid) | P(both exh.) | TVaR 99.5 pooled | Sum of standalone TVaRs | Diversification |
| --- | --- | --- | --- | --- | --- | --- |
| base | 10.06 | 0.0441 | 3.16e-05 | 124.0 | 147.9 | 16.2% |
| independent | 10.06 | 0.0272 | 3.92e-06 | 111.0 | 147.9 | 25.0% |
| common shock | 10.06 | 0.0505 | 4.40e-05 | 131.4 | 147.9 | 11.2% |
| rain stress | 11.17 | 0.0705 | 6.92e-05 | 125.2 | 155.4 | 19.4% |
| rain cover | 9.97 | 0.0441 | 3.16e-05 | 110.6 | 137.4 | 19.5% |

TVaR 99.5 (Tail Value at Risk) is the average payout in the worst 0.5% of terms, a common basis for sizing capital.
"Diversification" is 1 − pooled / standalone sum: the capital saved by holding both countries' risk together. The
expected payout is the same in base, independent and common shock (each country's own risk is unchanged), but the joint
tail is not: going from independent to common shock, the chance both are paid rises 1.9 times, the chance both are
exhausted 11 times, and the pooling saving falls from 25.0% to 11.2%. Pricing rules that look only at expected loss
(6.29% of the USD 160m principal in all three) cannot see this.

## Files

| Script | Output | What it is |
| --- | --- | --- |
| `adb_model.py` | screen | the exact model and the brief's four samplers |
| `adb_check.py` | `adb_check.txt` | all 25 reference values, with compute time |
| `brief_samplers.py` | `brief_samplers.txt` | four samplers at 4,096 / 16,384 / 65,536 paths, 500 repeats |
| `bottleneck.py` | `bottleneck.txt` | the same samplers at 16,384 and 131,072 paths, 30 repeats (earlier, smaller run) |
| `bond_decisions.py` | `bond_decisions.txt` | joint payout, joint exhaustion, pooled against standalone TVaR per scenario |
| `run_demo.py` | screen | one-command demo of this step and the headline results |

## Caveats

- Matching the 25 values shows that we read the brief's model correctly; it says nothing about whether the model's
  parameters are right for the real bond. The parameters, reference values and these outputs are covered by the Challenge
  non-disclosure terms (`LICENSE.txt`).
- The four samplers are our re-implementation from the brief's description. The official benchmark repository was
  requested from the organisers and had not arrived at submission, so it has not been run.
- Sampler errors are estimates from 500 repeats; the third digit can move with other seeds.
- `bond_decisions.py` uses only the brief's model; it does not model basis risk (the gap between the parametric index and
  actual damage).

**Next:** [Step 2 · The exact solver](2_exact_solver.md): the same exact calculation for pools of many members.

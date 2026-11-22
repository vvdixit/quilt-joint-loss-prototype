# Glossary

Plain-language definitions of the terms used in this repository. Terms are grouped by topic.

## Disaster risk finance

| Term | Meaning |
| --- | --- |
| **Pool / member** | A group of countries or sub-national regions that share disaster-risk capital. Each country or region is a member. |
| **Parametric payout** | A payout triggered by a measured hazard (for example earthquake shaking or rainfall), not by assessed damage. |
| **Trigger / attachment** | The hazard level at which a member's payout starts. "Both pay" means both members' triggers are met in the term. |
| **Cap / exhaustion** | Each member's payout is capped. A member is *exhausted* when its full cap has been paid. "Both exhausted" is the rarest target in the ADB benchmark. |
| **Term** | The bond's life: three years for the ADB bond, modelled year by year. |
| **Joint loss** | The pool's total payout, which depends on how members' losses move together. |
| **Shared (common) event** | An event, such as one large earthquake or storm, that affects several members at once. Shared events create dependence. |
| **Footprint** | The set of members that one event pays. Footprint size decides whether exact computation is practical. |
| **Event-loss table (ELT)** | A catastrophe model's output: a list of simulated events with their rates and the losses (here payouts) they cause. |
| **VaR 99.5** | Value at Risk: the loss exceeded with probability 0.5% (a 1-in-200 loss). |
| **TVaR 99.5** | Tail Value at Risk: the average loss in the worst 0.5% of outcomes. Used to size capital. |
| **Member's share (allocation)** | Each member's contribution to the pool's TVaR (Euler allocation). Shares add up to the TVaR and decide what each member pays in. |
| **Scenario** | One of the brief's five settings for how the two countries' risks are linked (base, independent, common shock, rain stress, rain cover). |
| **Target** | One of the brief's five quantities: expected loss, chance both pay, chance the loss exceeds USD 80m, expected excess over USD 80m, chance both are exhausted. |
| **Cell** | One target under one scenario: 5 × 5 = 25 benchmark cells. |

## Classical computation

| Term | Meaning |
| --- | --- |
| **Monte Carlo (plain simulation)** | Simulate many random three-year terms and average. Error falls as 1/√(number of runs). |
| **Sobol / quasi-Monte Carlo** | Simulation with evenly spread rather than random points. |
| **Stratified sampling** | Simulation that fixes how many runs fall into each group of outcomes. |
| **Importance sampling (IS)** | Simulation that over-samples rare, important outcomes and corrects with a weight (the *likelihood ratio*). |
| **Tilt / power tilt** | A family of importance-sampling proposals that push sampling towards larger losses; "tilted simulation" uses one. |
| **Conditional Monte Carlo** | Simulate only the shared-event counts and compute each member's payout exactly given them. Much less noisy on these models. |
| **Exact solver** | Our quantum-inspired method: it adds up every possible outcome exactly, with no sampling error, by eliminating shared-event counts one at a time. |
| **Tensor network** | A way of writing a large joint table as many small linked tables. Our exact solver is a contraction of such a network; the term comes from quantum physics, hence "quantum-inspired". |
| **Largest table (states)** | The biggest intermediate table the exact solver holds. It sets the cost: small for local footprints, huge for wide ones. |
| **Elimination order / min-fill** | The order in which shared events are summed out. A good order (min-fill heuristic, chain order) keeps the largest table small. |
| **Dry run** | Counting the largest table before computing, to decide in advance between exact computation and simulation. |
| **Break-even** | The accuracy at which exact computation and simulation take the same time. |

## Quantum computation

| Term | Meaning |
| --- | --- |
| **Qubit** | The basic unit of a quantum computer. *Logical qubits* are error-corrected qubits built from many *physical qubits*. |
| **Amplitude** | Here, the probability we want to estimate, encoded in a quantum state. |
| **Quantum amplitude estimation (QAE)** | An algorithm that estimates that probability. In principle its error falls as 1/(number of queries), against 1/√(runs) for simulation. |
| **Loading circuit (loader)** | The circuit that prepares the distribution of three-year outcomes. With the payout oracle it forms the operator called 𝒜. |
| **Payout oracle** | The circuit that marks the outcomes counted by a target (for example "both exhausted"). |
| **Query** | One application of the loading-and-payout circuit or its inverse: the quantum counterpart of one simulated run. A shot with k Grover steps uses 2k + 1 queries. |
| **Grover step (iterate)** | One amplification step; repeating it k times sharpens the estimate. |
| **MLAE** | Maximum-likelihood amplitude estimation: runs a fixed schedule of depths and fits the answer. The headline estimator here. |
| **IQAE** | Iterative amplitude estimation: chooses depths adaptively. Needs fewer Grover steps, but sometimes larger errors. |
| **Importance-sampled QAE** | QAE whose loader uses the brief's importance-sampling proposal, with the weight built into the payoff. |
| **W, W′** | The largest likelihood-ratio weight, which scales the payoff. W is exact; W′ is a bound computed without the exact solver. |
| **Noise-free / noisy simulation** | Classical simulation of the circuits, without or with a model of hardware errors (two-qubit error rates such as 10⁻³). |
| **All-to-all / heavy-hex** | Qubit connectivity: every pair connected (trapped ions) or IBM's sparse layout, which needs extra gates for routing. |
| **CX / Toffoli** | Two-qubit and three-qubit gates; their counts measure circuit size on today's devices. |
| **T gate** | The expensive gate on error-corrected machines; T counts and T gates per second set fault-tolerant run time. |
| **Magic-state factory** | The part of an error-corrected machine that produces T gates. |
| **T-depth** | The number of sequential T layers; it limits how fast one machine can run however many factories it has. |
| **Contagion** | One member's damage raising its neighbours' later risk. No classical shortcut is known there, which makes it the Phase 2 test. |

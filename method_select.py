"""
Choosing between the exact pass and simulation before running either (review 5, 14 Nov 2026).

 dry_run_work(obj)  the exact pass's work, without building a table: sum over min-fill elimination steps of the entries of
                    the table each step builds (complexity._eliminate_minfill on the factor scopes of tw_alloc).  The exact
                    time is predicted as a * work * (number of generating-function points), a fitted on other pools.
 pilot(pool, st)    a short run of each conditional estimator (strat, is2, ce; ce includes its tilt), B batches of b draws:
                    per-draw variance of every allocation and of the TVaR from the spread of batch means, and CPU per draw.
                    Predicted simulation time to a target = CPU per draw x per-draw variance / tolerance^2 (+ ce pilot).
 evaluate           (python3 method_select.py): over the pools of allocation_benchmark3 (bench3/*.json, 'pilot' pass), how
                    often the rule picks the method that was in fact faster for each target and tolerance, and the time lost
                    when it does not (regret), with the pilot's own cost counted against the rule.  The exact-time
                    coefficient is fitted leaving out the pool's own geometry (leave-one-geometry-out).
"""
import math, time, json, glob, os, sys
import numpy as np

def dry_run_work(obj):
    from complexity import _eliminate_minfill
    fz = obj.factors_z if hasattr(obj, "factors_z") else (lambda k, H: __import__("complexity")._factors_z(obj, k, H))
    dom, F, _ = fz(np.zeros(1), 2); scopes = {k: set(f[0]) for k, f in enumerate(F)}; mine = {k: set(v) for k, v in scopes.items()}
    work = [0.0]
    def step(v, fids, nxt):
        u = set().union(*[mine.pop(f) for f in fids]); work[0] += math.prod(dom[w] for w in u); mine[nxt] = u - {v}
    _eliminate_minfill(dom, scopes, step)
    h = int(sum(c * u for c, u in zip(obj.caps, obj.unit))) + 1; H = 1 << max(1, (h - 1).bit_length())
    return dict(entries=work[0], H=H, points=H // 2 + 1)

def pilot(pool, st, B=10, b=400, seed=5):
    from mc_baselines import estimate, ce_tilt
    from hetero_benchmark import tail_measures
    out = {}
    for name in ("strat", "is2", "ce"):
        rng = np.random.default_rng(seed); c0 = time.process_time(); kw = {}
        if name == "is2": kw = {"kappa": 2.0}
        if name == "ce": kw = {"tilt": ce_tilt(st, 2000, rng)}
        c1 = time.process_time(); As, Ts = [], []
        for _ in range(B):
            (pp, ww), _ = estimate(st, b, rng, **kw); v, tv, A = tail_measures(pp, ww); As.append(A); Ts.append(tv)
        c2 = time.process_time(); As, Ts = np.array(As), np.array(Ts)
        out[name] = dict(setup_cpu=c1 - c0, cpu_per_draw=(c2 - c1) / (B * b), var_A=(As.var(0, ddof=1) * b).tolist(),
                         var_tvar=float(Ts.var(ddof=1) * b), mean_A=As.mean(0).tolist(), mean_tvar=float(Ts.mean()))
    return out

FLOOR, UNIT = 0.1, 10.0

def predicted_sim(rec, tgt, tau):
    """predicted best simulation time from the pilot alone (no exact values used)."""
    best = np.inf
    for name, m in rec["pilot"].items():
        A = np.abs(np.array(m["mean_A"])); vA = np.array(m["var_A"])
        if tgt == "tvar": need = m["var_tvar"] / (tau / 10 * m["mean_tvar"]) ** 2
        elif tgt == "median": need = np.median(vA / (tau * np.maximum(A, 1e-12)) ** 2)
        else: need = (vA / np.maximum(tau * A, FLOOR / UNIT) ** 2).max()
        best = min(best, (m["setup_cpu"] if name == "ce" else 0.0) + m["cpu_per_draw"] * need)
    return best

def pilot_cost(rec): return sum(m["setup_cpu"] + m["cpu_per_draw"] * 4000 for m in rec["pilot"].values())

if __name__ == "__main__":
    from allocation_benchmark3_summary import sim_time
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench3", "*_*_*_*.json"))]
    recs = [r for r in recs if "pilot" in r and "work" in r]
    geo = lambda r: r["geometry"]
    print(f"Method selection on {len(recs)} pools (bench3, pilot pass): exact time predicted from dry-run work (fit leaving out the pool's "
          f"geometry); simulation time predicted from a pilot of 3 x 4,000 draws (+ cross-entropy tilt).\n")
    X = lambda r: r["work"]["entries"] * r["work"]["points"]
    pred_ex = {}
    for g in {geo(r) for r in recs}:
        tr = [r for r in recs if geo(r) != g]
        a = float(np.exp(np.median([math.log(r["exact_cpu_quiet"] / X(r)) for r in tr])))   # robust log-scale fit, slope 1
        for r in recs:
            if geo(r) == g: pred_ex[id(r)] = a * X(r)
    err = [math.log10(pred_ex[id(r)] / r["exact_cpu_quiet"]) for r in recs]
    print(f"exact-time prediction: median |log10 error| {np.median(np.abs(err)):.2f} (factor {10 ** np.median(np.abs(err)):.2f}), "
          f"90th percentile factor {10 ** np.quantile(np.abs(err), 0.9):.2f}")
    for tgt in ("tvar", "median", "all"):
        for tau in (0.003, 0.01, 0.03):
            right = 0; regret = []; rule_t = []; oracle_t = []
            for r in recs:
                ex, sim = r["exact_cpu_quiet"], sim_time(r, tgt, tau); pe, ps = pred_ex[id(r)], predicted_sim(r, tgt, tau)
                pick_exact = pe < ps; truth_exact = ex < sim; right += pick_exact == truth_exact
                t_rule = (ex if pick_exact else sim) + pilot_cost(r); t_or = min(ex, sim)
                rule_t.append(t_rule); oracle_t.append(t_or); regret.append(t_rule / t_or)
            print(f"  target {tgt:6s} tol {tau:5.1%}: rule picks the faster method in {right}/{len(recs)} pools; total time rule / oracle "
                  f"{sum(rule_t) / sum(oracle_t):.2f} (exact always {sum(r['exact_cpu_quiet'] for r in recs) / sum(oracle_t):.2f}, simulation always "
                  f"{sum(sim_time(r, tgt, tau) for r in recs) / sum(oracle_t):.2f}); median per-pool regret {np.median(regret):.2f}, 90th pct {np.quantile(regret, .9):.2f}")

    print("\nStaged rule: predict the exact time from the dry run; if it is below the cost of a pilot, run the exact pass with no pilot;"
          "\notherwise run the pilot and pick the method with the smaller predicted time.  Pilot draws are not credited to the"
          "\nsimulation estimate (conservative).  'strat pilot' = stratified estimator only (no tilt to fit).")
    def pilot_cost_strat(rec): m = rec["pilot"]["strat"]; return m["setup_cpu"] + m["cpu_per_draw"] * 4000
    def predicted_sim_strat(rec, tgt, tau):
        r2 = dict(rec); r2["pilot"] = {"strat": rec["pilot"]["strat"]}; return predicted_sim(r2, tgt, tau)
    for label, pc, ps_f in (("full pilot ", pilot_cost, predicted_sim), ("strat pilot", pilot_cost_strat, predicted_sim_strat)):
        for tgt in ("tvar", "median", "all"):
            for tau in (0.003, 0.01, 0.03):
                right = 0; rule_t = []; oracle_t = []; regret = []; skipped = 0
                for r in recs:
                    ex, sim = r["exact_cpu_quiet"], sim_time(r, tgt, tau); pe = pred_ex[id(r)]; cost = pc(r)
                    if pe <= cost: pick_exact, over = True, 0.0; skipped += 1
                    else: pick_exact, over = pe < ps_f(r, tgt, tau), cost
                    right += pick_exact == (ex < sim); t = (ex if pick_exact else sim) + over; rule_t.append(t); oracle_t.append(min(ex, sim)); regret.append(t / min(ex, sim))
                print(f"  {label} {tgt:6s} tol {tau:5.1%}: no pilot in {skipped}/{len(recs)}; faster method in {right}/{len(recs)}; total rule/oracle "
                      f"{sum(rule_t) / sum(oracle_t):.2f} (exact always {sum(r['exact_cpu_quiet'] for r in recs) / sum(oracle_t):.2f}, simulation always "
                      f"{sum(sim_time(r, tgt, tau) for r in recs) / sum(oracle_t):.2f}); per-pool regret median {np.median(regret):.2f}, 90th pct {np.quantile(regret, .9):.2f}")

    print("\nSame staged rule with the stratified pilot's draws kept as the start of the simulation run (sequential sampling:"
          "\nif simulation is chosen, the run continues from the pilot, so its cost is max(simulation time, pilot cost)).")
    for tgt in ("tvar", "median", "all"):
        for tau in (0.003, 0.01, 0.03):
            right = 0; rule_t = []; oracle_t = []; regret = []; skipped = 0
            for r in recs:
                ex, sim = r["exact_cpu_quiet"], sim_time(r, tgt, tau); pe = pred_ex[id(r)]; cost = pilot_cost_strat(r)
                if pe <= cost: pick_exact, t = True, ex; skipped += 1
                else:
                    pick_exact = pe < predicted_sim_strat(r, tgt, tau); t = ex + cost if pick_exact else max(sim, cost)
                right += pick_exact == (ex < sim); rule_t.append(t); oracle_t.append(min(ex, sim)); regret.append(t / min(ex, sim))
            print(f"  strat pilot, reused {tgt:6s} tol {tau:5.1%}: no pilot in {skipped}/{len(recs)}; faster method in {right}/{len(recs)}; total rule/oracle "
                  f"{sum(rule_t) / sum(oracle_t):.2f} (exact always {sum(r['exact_cpu_quiet'] for r in recs) / sum(oracle_t):.2f}, simulation always "
                  f"{sum(sim_time(r, tgt, tau) for r in recs) / sum(oracle_t):.2f}); per-pool regret median {np.median(regret):.2f}, 90th pct {np.quantile(regret, .9):.2f}")

    print("\nHeld-out evaluation (review 6): the rule's form (staged, stratified pilot, pilot draws reused) is fixed; pools split by"
          "\nseed into two halves within every cell; the throughput constant is fitted on the first half of the OTHER geometries;"
          "\nreported on the second half.  When the rule chooses simulation it is credited only with the piloted (stratified)"
          "\nestimator.  Per-pool regret = rule time / oracle time (oracle = faster of exact and best-of-four simulation).")
    def strat_time(rec, tgt, tau):
        r2 = dict(rec); r2["mc"] = {"strat": rec["mc"]["strat"]}; return sim_time(r2, tgt, tau)
    cells = {}
    for r in recs: cells.setdefault((r["geometry"], r["strength"], r["n"]), []).append(r)
    first, second = [], []
    for k, v in cells.items():
        v = sorted(v, key=lambda x: x["seed"]); first += v[:len(v) // 2]; second += v[len(v) // 2:]
    pe2 = {}
    for g in {geo(r) for r in recs}:
        tr = [r for r in first if geo(r) != g]
        a = float(np.exp(np.median([math.log(r["exact_cpu_quiet"] / X(r)) for r in tr])))
        for r in second:
            if geo(r) == g: pe2[id(r)] = a * X(r)
    for tgt in ("tvar", "median", "all"):
        for tau in (0.003, 0.01, 0.03):
            rule_t, oracle_t, regret, right = [], [], [], 0
            for r in second:
                ex, sim = r["exact_cpu_quiet"], sim_time(r, tgt, tau); st = strat_time(r, tgt, tau); pe = pe2[id(r)]; cost = pilot_cost_strat(r)
                if pe <= cost: pick, t = True, ex
                else:
                    pick = pe < predicted_sim_strat(r, tgt, tau); t = ex + cost if pick else max(st, cost)
                right += pick == (ex < sim); o = min(ex, sim); rule_t.append(t); oracle_t.append(o); regret.append(t / o)
            print(f"  held-out {tgt:6s} tol {tau:5.1%}: {len(second)} pools; faster method in {right}; total rule/oracle {sum(rule_t) / sum(oracle_t):.2f} "
                  f"(exact always {sum(r['exact_cpu_quiet'] for r in second) / sum(oracle_t):.2f}, simulation always {sum(sim_time(r, tgt, tau) for r in second) / sum(oracle_t):.2f}); "
                  f"per-pool regret median {np.median(regret):.2f}, 90th pct {np.quantile(regret, .9):.2f}, max {max(regret):.1f}")

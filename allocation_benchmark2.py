"""
Section 4.2, redone after review 3 (7 Nov 2026): exact elimination against engineered Monte Carlo for the TVaR (Euler)
allocation of heterogeneous multi-region pools, several random pools per cell, one-dimensional and two-dimensional
geographies.  Raw results go to bench2/<geometry>_<strength>_<n>_<seed>.json; allocation_benchmark2_summary.py makes
the tables.

Geographies (shock sets), regions heterogeneous as in hetero_benchmark (caps 2-4 steps, 1-5 units of USD 10m per step,
lognormal rates, severities mixed from the ADB Kyrgyz and Tajik laws), three-year term:
 coast  regions along a coast or river; a shock for every pair and every triple of neighbours (hetero_benchmark pools)
 grid   regions on an r x c grid; a shock for every pair of edge-adjacent cells
 india  India's 36 states and union territories; a shock for every pair sharing a border (india_edges.json)
Strength: 'weak' (shocks carry a median 23-31% of a region's rate) or 'strong' (about half; own rate >= 10%).

Methods, all single-threaded (OMP / Accelerate threads = 1), in the same process one after another:
 exact   tw_alloc, min-fill order (planning included): loss pmf and every allocation weight in one forward-backward pass
 plain   event simulation of own and shock events and severities (hetero_benchmark.mc_estimates)
 strat   conditional Monte Carlo on the shock counts, stratified on the number of shock events (mc_baselines)
 is2     the same with a uniform tilt of the shock rates (kappa 2), self-normalised
 ce      the same with a per-shock cross-entropy tilt toward the pool tail (mc_baselines.ce_tilt; pilot time recorded)
Each Monte Carlo method: R independent replications of N draws; per-region RMSE against the exact allocation.
Wall-clock and CPU time (time.process_time) are both recorded; CPU time is less sensitive to other load on the machine.
Usage: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 allocation_benchmark2.py geometry strength size seed [...]
       (size = n for coast, 'rxc' for grid, 36 for india; arguments repeat in groups of four)
"""
import sys, os, json, math, time
import numpy as np
from complexity import Pool, tw_alloc, plan
from hetero_benchmark import coast_pool, coast_pool_strong, shock_share, tail_measures, mc_estimates, T
from mc_baselines import setup, estimate, ce_tilt
from tn_mps import L_K, lam_K, L_T, lam_T

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "bench2")

def pool_from_sets(n, sets, seed, strength, share=0.7):
    """heterogeneous regions as in hetero_benchmark, with one shock per set in `sets`."""
    rng = np.random.default_rng(seed)
    wK, wT = np.asarray(lam_K) / L_K, np.asarray(lam_T) / L_T
    caps = list(rng.choice([2, 3, 4], n)); unit = list(rng.integers(1, 6, n))
    rate = L_K * np.exp(rng.normal(0, 0.5, n)); sev = []
    for i in range(n):
        a = rng.uniform(); w = a * wK + (1 - a) * wT; c = caps[i]
        sev.append(np.append(w[:c - 1], w[c - 1:].sum()))
    deg = np.zeros(n)
    for S in sets: deg[S] += 1
    if strength == "weak":
        shocks = [[S, 0.10 * rate[S].min() * math.exp(rng.normal(0, 0.5))] for S in sets]
    else:
        shocks = [[S, share / deg.max() * rate[S].min() * math.exp(rng.normal(0, 0.3))] for S in sets]
    load = np.zeros(n)
    for S, mu in shocks: load[S] += mu
    scale = np.minimum(1.0, 0.9 * rate / np.maximum(load, 1e-300))           # keep at least 10% own rate
    for sh in shocks: sh[1] *= scale[sh[0]].min()
    own = rate.copy()
    for S, mu in shocks: own[S] -= mu
    assert (own > 0).all()
    return Pool(caps, list(own), sev, [(list(S), mu) for S, mu in shocks], t=T, unit=unit)

def grid_sets(r, c):
    ix = lambda a, b: a * c + b; out = []
    for a in range(r):
        for b in range(c):
            if b + 1 < c: out.append([ix(a, b), ix(a, b + 1)])
            if a + 1 < r: out.append([ix(a, b), ix(a + 1, b)])
    return out

def make(geometry, strength, size, seed):
    if geometry == "coast":
        n = int(size); return (coast_pool if strength == "weak" else coast_pool_strong)(n, seed=seed)
    if geometry == "coast4":
        n = int(size); return pool_from_sets(n, [list(range(s, s + r)) for r in (2, 3, 4) for s in range(n - r + 1)], seed, strength)
    if geometry == "grid":
        r, c = (int(x) for x in size.split("x")); return pool_from_sets(r * c, grid_sets(r, c), seed, strength)
    if geometry == "india":
        d = json.load(open(os.path.join(HERE, "india_edges.json")))
        edges = [[int(a), int(b)] for a, b in d["edges"]]; return pool_from_sets(int(d["n"]), edges, seed, strength)
    raise ValueError(geometry)

def run_cell(geometry, strength, size, seed):
    for attempt in range(20):                                   # a draw whose shocks exceed some region's rate is skipped
        try:
            pool = make(geometry, strength, size, seed); break
        except AssertionError:
            seed += 1000
    n = pool.n
    tag = f"{geometry}_{strength}_{size}_{seed}"; rec = dict(geometry=geometry, strength=strength, size=size, seed=seed, n=n,
                                                             shocks=len(pool.shocks), share=shock_share(pool))
    e = plan(pool, "all", "minfill"); chunk = 32 if e <= 2 ** 21 else (4 if e <= 2 ** 24 else 2)   # smaller chunks for big tables
    times, cpus = [], []
    for rep in range(3):
        t0, c0 = time.perf_counter(), time.process_time(); p, w, info = tw_alloc(pool, order="minfill", chunk=chunk)
        times.append(time.perf_counter() - t0); cpus.append(time.process_time() - c0)
        if times[-1] > 60 or (times[-1] > 20 and rep >= 1): break
    v, tv, A = tail_measures(p, w)
    rec.update(exact_time=min(times), exact_times=times, exact_cpu=min(cpus), exact_cpus=cpus, width=info["width"], var=int(v), tvar=float(tv), A=A.tolist(),
               mass_err=float(abs(p.sum() - 1)))
    print(f"{tag}: n={n}, {len(pool.shocks)} shocks, share {rec['share']:.0%}; exact {min(times):.2f} s (runs "
          f"{', '.join(f'{x:.2f}' for x in times)}; cpu {min(cpus):.2f} s), width {info['width']:.1f} bits; VaR {v * 10}m TVaR {tv * 10:.1f}m", flush=True)
    R = 32 if n <= 100 else 24; st = setup(pool); rec["mc"] = {}
    def record(name, N, runs, dt, cpu, extra=None):
        E = np.array([r[1] for r in runs]); et = np.array([r[0] for r in runs])
        rmse = np.sqrt(np.mean((E - A) ** 2, 0)); bias = E.mean(0) - A
        rec["mc"][name] = dict(N=N, R=len(runs), dt=dt, cpu=cpu, rmse=rmse.tolist(), bias=bias.tolist(),
                               tvar_rmse=float(np.sqrt(np.mean((et - tv) ** 2))), **(extra or {}))
        rel = rmse / np.abs(A)
        print(f"  {name:5s} N={N:>7d} {dt:7.3f} s/run (cpu {cpu:.3f}) | rel. RMSE median {np.median(rel):.4f}, p90 {np.quantile(rel, .9):.4f}, "
              f"max {rel.max():.4f} | time for 1% (median) {dt * (np.median(rel) / .01) ** 2:8.2f} s", flush=True)
    Np = 10 ** 5; rng = np.random.default_rng(1000 + seed); t0, c0 = time.perf_counter(), time.process_time()
    runs = [mc_estimates(pool, Np, rng)[1:3] for _ in range(R)]
    record("plain", Np, runs, (time.perf_counter() - t0) / R, (time.process_time() - c0) / R)
    Nc = 10 ** 4
    for name, kw in (("strat", {}), ("is2", {"kappa": 2.0})):
        rng = np.random.default_rng(23 + seed); t0, c0 = time.perf_counter(), time.process_time(); runs = []
        for _ in range(R):
            (pp, ww), _ = estimate(st, Nc, rng, **kw); vv, tt, AA = tail_measures(pp, ww); runs.append((tt, AA))
        record(name, Nc, runs, (time.perf_counter() - t0) / R, (time.process_time() - c0) / R)
    rng = np.random.default_rng(57 + seed); t0, c0 = time.perf_counter(), time.process_time(); mq = ce_tilt(st, 2000, rng)
    tp, cp = time.perf_counter() - t0, time.process_time() - c0
    t0, c0 = time.perf_counter(), time.process_time(); runs = []
    for _ in range(R):
        (pp, ww), _ = estimate(st, Nc, rng, tilt=mq); vv, tt, AA = tail_measures(pp, ww); runs.append((tt, AA))
    record("ce", Nc, runs, (time.perf_counter() - t0) / R, (time.process_time() - c0) / R,
           dict(pilot=tp, pilot_cpu=cp, tilt_median=float(np.median(mq / st["mus"]))))
    if os.environ.get("BENCH_QUIET"):                      # run alone: these timings are already quiet
        rec["exact_cpu_quiet"] = rec["exact_cpu"]
        for m in rec["mc"].values():
            m["cpu_quiet"] = m["cpu"]
            if "pilot_cpu" in m: m["pilot_cpu_quiet"] = m["pilot_cpu"]
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(os.path.join(OUT, tag + ".json"), "w"))

if __name__ == "__main__":
    a = sys.argv[1:]
    for k in range(0, len(a), 4):
        run_cell(a[k], a[k + 1], a[k + 2], int(a[k + 3]))

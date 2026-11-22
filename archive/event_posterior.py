"""
Paper I, Section 4.8: capital allocation under catalogue uncertainty for the six-country Central Asian pool.

Run:  python3 -I event_posterior.py data/usgs/usgs_centralasia_M5_1973_2025.csv [replicates]   (untrusted data)

Catalogue uncertainty by bootstrap: the 53 catalogue years are resampled with replacement; each replicate refits the
Gutenberg-Richter b-value, the event rate and the epicentre distribution, rebuilds a 50,000-year stochastic catalogue
and its event-loss table (event_set.py; the trigger t1 stays the contract's, fixed from the original record), and
computes exactly the three-year 99.5% TVaR, every country's TVaR allocation, each country's standalone TVaR and the
pool's diversification benefit (sum of standalone TVaRs minus the pool's TVaR).
The same replicates are also estimated by plain simulation of their event-loss tables with N terms: the spread of the
simulated allocations across replicates is the catalogue uncertainty plus simulation noise, and the share of the
variance that is noise says how many terms nested simulation needs before its spread reflects the catalogue alone.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from usgs_fit import load, smax, steps, annual, COUNTRIES, YEARS
from event_set import Catalogue, pools, simulate, p_exhausted, STEP, CAP
from sparse_event_set import exact_event_vectors
from event_model import EventPool
from complexity import tw_alloc
from hetero_benchmark import tail_measures

def exact(pool):
    p, w, _ = tw_alloc(pool, order="minfill", chunk="auto"); return tail_measures(p, w)

def event_exact(vecs, rates):
    r = exact_event_vectors(vecs, rates, [CAP] * vecs.shape[1], term=3.0)
    return r["var"], r["tv"], r["alloc"], r["p2"]

def standalone(vecs, rates, i):
    use = vecs[:, i] > 0
    r = exact_event_vectors(vecs[use, i:i + 1], rates[use], [CAP], term=3.0)
    return r["tv"]

def mix_law(pool, i):
    """region i's marginal severity law over all its events (own and shared), rate-weighted."""
    w = pool.own[i] * pool.sev[i]
    for s in pool.shocks:
        if i in s["S"]: w = w + s["mu"] * s["sev"][i]
    return w / w.sum()

def mc(vecs, rates, N, rng):
    X = simulate(vecs, rates, 3.0, N, rng); L = X.sum(1); h = CAP * X.shape[1] + 1
    p = np.bincount(L, minlength=h) / N; W = np.zeros((X.shape[1], h))
    for i in range(X.shape[1]): W[i] = np.bincount(L, weights=X[:, i], minlength=h) / N
    return tail_measures(p, W)

if __name__ == "__main__":
    ev = load(sys.argv[1]); R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; YRS = 50000
    t1 = min(np.arange(3.0, 7.01, 0.05), key=lambda t: abs(annual(ev, steps(smax(ev), t))[:, [3, 4]].astype(bool).mean() - 0.039))
    by_year = {y: [e for e in ev if e[0] == y] for y in YEARS}; rng = np.random.default_rng(2026)
    rows = []; t_ex = t_cat = t_mc = 0.0; NMC = (10 ** 5, 10 ** 6)
    for r in range(R + 1):
        yrs = YEARS if r == 0 else list(rng.choice(YEARS, len(YEARS), replace=True))   # replicate 0 = the catalogue itself
        evr = [e for y in yrs for e in by_year[y]]
        c0 = time.process_time(); cat = Catalogue(evr, years=YRS, seed=(7 if r == 0 else 100 + r)); vecs, rates = cat.elt(t1); A, B, C = pools(vecs, rates); t_cat += time.process_time() - c0
        c0 = time.process_time()
        v, tv, alloc, p2a = event_exact(vecs, rates)
        sa = np.array([standalone(vecs, rates, i) for i in range(A.n)])
        coarse = {"A": (tv, alloc, p2a)}
        for k, P in (("B", B), ("C", C)):
            _, tvk, ak = exact(P); coarse[k] = (tvk, ak, p_exhausted(P, 2))
        t_ex += time.process_time() - c0
        c0 = time.process_time(); sims = [mc(vecs, rates, N, rng)[2] for N in NMC]; t_mc += time.process_time() - c0
        rows.append(dict(b=cat.b, rate=cat.rate, tv=tv, A=alloc, sa=sa, div=sa.sum() - tv, mc=sims, coarse=coarse, nmulti=float(rates[(vecs > 0).sum(1) > 1].sum())))
        if r % 25 == 0: print(f"replicate {r}: b {cat.b:.3f}, {cat.rate:.1f} events/yr, TVaR {tv * STEP:.1f}m", flush=True)
    res_A = []                                                                # resolution: the catalogue itself, 10 seeds
    for sd in range(10):
        cat = Catalogue(ev, years=YRS, seed=900 + sd); vecs, rates = cat.elt(t1); res_A.append(event_exact(vecs, rates)[:3])
    base, reps = rows[0], rows[1:]
    q = lambda x: np.percentile(x, [5, 50, 95])
    print(f"\nproxy trigger t1 = {t1:.2f}; {R} bootstrap replicates of the 53 catalogue years; three-year term; USD m")
    print(f"b-value: catalogue {base['b']:.3f}, bootstrap 90% interval {q([r['b'] for r in reps])[[0, 2]].round(3)}; "
          f"rate {base['rate']:.1f}/yr, {q([r['rate'] for r in reps])[[0, 2]].round(1)}; multi-country paying events "
          f"{base['nmulti']:.4f}/yr, {q([r['nmulti'] for r in reps])[[0, 2]].round(4)}")
    print(f"pool TVaR99.5: catalogue {base['tv'] * STEP:.1f}, bootstrap median {q([r['tv'] for r in reps])[1] * STEP:.1f}, 90% interval "
          f"{(q([r['tv'] for r in reps])[[0, 2]] * STEP).round(1)}")
    print(f"diversification benefit (sum of standalone TVaRs - pool TVaR): catalogue {base['div'] * STEP:.1f}, 90% interval "
          f"{(q([r['div'] for r in reps])[[0, 2]] * STEP).round(1)}")
    Aex = np.array([r["A"] for r in reps]) * STEP
    print("allocation by country (exact): catalogue value, bootstrap median [5%, 95%]; share of pool TVaR")
    for i, c in enumerate(COUNTRIES):
        lo, md, hi = q(Aex[:, i]); sh = q(Aex[:, i] / (np.array([r['tv'] for r in reps]) * STEP))
        print(f"  {c:12s} {base['A'][i] * STEP:6.1f} | {md:6.1f} [{lo:5.1f}, {hi:5.1f}] | share {sh[1]:.1%} [{sh[0]:.1%}, {sh[2]:.1%}]")
    rank = np.argsort(-Aex, axis=1); top = np.argmax(base["A"])
    print(f"  largest allocation: {COUNTRIES[top]} in the catalogue; same country largest in {np.mean(rank[:, 0] == top):.0%} of replicates "
          f"({', '.join(f'{COUNTRIES[k]} {np.mean(rank[:, 0] == k):.0%}' for k in range(len(COUNTRIES)) if np.mean(rank[:, 0] == k) > 0)})")
    p2 = np.array([r["coarse"]["A"][2] for r in reps])
    print(f"P(>= 2 countries exhausted), exact event set: catalogue {base['coarse']['A'][2]:.2e}, 90% interval {q(p2)[[0, 2]]}")
    for k in ("B", "C"):                                                      # coarse models against the event set, same replicate
        eA = np.array([r["coarse"][k][1] / r["coarse"]["A"][1] - 1 for r in reps]); eT = np.array([r["coarse"][k][0] / r["coarse"]["A"][0] - 1 for r in reps])
        eP = np.array([r["coarse"][k][2] / r["coarse"]["A"][2] - 1 for r in reps]); b0 = base["coarse"]
        print(f"model {k} against the exact event set: TVaR {b0[k][0] / b0['A'][0] - 1:+.1%} (bootstrap median {np.median(eT):+.1%} [{q(eT)[0]:+.1%}, {q(eT)[2]:+.1%}]), "
              f"P(>=2 exhausted) {b0[k][2] / b0['A'][2] - 1:+.1%} ({np.median(eP):+.1%} [{q(eP)[0]:+.1%}, {q(eP)[2]:+.1%}])")
        print("   allocation error by country, catalogue | bootstrap median [5%, 95%] | share of replicates with the catalogue's sign | "
              "error / half-width of the exact allocation's 90% interval")
        for i, c in enumerate(COUNTRIES):
            e0 = b0[k][1][i] / b0["A"][1][i] - 1; lo, md, hi = q(eA[:, i]); hw = (q(Aex[:, i])[2] - q(Aex[:, i])[0]) / 2 / q(Aex[:, i])[1]
            print(f"   {c:12s} {e0:+6.1%} | {md:+6.1%} [{lo:+6.1%}, {hi:+6.1%}] | {np.mean(np.sign(eA[:, i]) == np.sign(e0)):4.0%} | {abs(md) / hw:.2f}")
    tops = {}
    print("top allocated country by representation: catalogue value | bootstrap frequency")
    for model in ("A", "B", "C"):
        idx = np.array([int(np.argmax(r["coarse"][model][1])) for r in reps])
        tops[model] = idx
        freq = np.bincount(idx, minlength=len(COUNTRIES)) / len(idx)
        base_top = int(np.argmax(base["coarse"][model][1]))
        print(f"  {model}: {COUNTRIES[base_top]} | " + ", ".join(f"{COUNTRIES[i]} {freq[i]:.0%}" for i in range(len(COUNTRIES)) if freq[i] > 0))
    print("top-country rank changes relative to event-specific model: "
          + ", ".join(f"{model} {np.mean(tops[model] != tops['A']):.0%}" for model in ("B", "C")))
    var_ex = Aex.var(0, ddof=1); Ares = np.array([x[2] for x in res_A]) * STEP
    print(f"resolution of a {YRS:,}-year stochastic catalogue (original catalogue, 10 seeds): TVaR sd {np.std([x[1] for x in res_A], ddof=1) * STEP:.2f}m; "
          "allocation sd as a share of the bootstrap sd: " + ", ".join(f"{c[:3]} {Ares[:, i].std(ddof=1) / math.sqrt(var_ex[i]):.2f}" for i, c in enumerate(COUNTRIES)))
    for j, N in enumerate(NMC):
        Amc = np.array([r["mc"][j] for r in reps]) * STEP; noise = ((Amc - Aex) ** 2).mean(0)
        print(f"nested simulation with {N:,} terms per replicate: spread of simulated allocations / exact spread "
              + ", ".join(f"{c[:3]} {math.sqrt(Amc[:, i].var(ddof=1) / var_ex[i]):.2f}" for i, c in enumerate(COUNTRIES))
              + f" | noise share of variance {np.median(noise / (noise + var_ex)):.0%} (median over countries); terms for noise below 10% of the "
              f"catalogue variance: {N * np.max(noise / var_ex) / 0.1:,.0f}")
    print(f"time per replicate: stochastic catalogue and event-loss table {t_cat / (R + 1):.2f} s, exact pool computations {t_ex / (R + 1):.2f} s, "
          f"simulation {t_mc / (R + 1):.2f} s for {sum(NMC):,} terms")

"""Held-out test of the break-even law (16 Nov 2026, referee 4).  For each bench3 pool the law is evaluated from quantities
that do not use the replications that define the measured break-even:
  V_hat  = the worst share's per-draw relative variance of the stratified estimator from its independent pilot
           (4,000 draws in ten batches; method_select.pilot), c_s_hat = the pilot's CPU per draw;
  T_e_hat = c_e x P x E, E and P from the dry run, c_e fitted (median) on the pools of the OTHER geometries;
  predicted delta_hat = sqrt(c_s_hat V_hat / T_e_hat)  (no USD floor; exact time without the order search).
Measured: delta* for the same stratified estimator from its 24-32 replications: 0.01 sqrt(T_strat(1%) / T_exact).
Run: python3 breakeven_heldout.py > breakeven_heldout.txt"""
import json, glob, numpy as np
R = []
for f in sorted(glob.glob("bench3/*_*_*_*.json")):
    r = json.load(open(f))
    if "pilot" not in r or "work" not in r: continue
    A = np.abs(np.array(r["A"])); m = r["mc"]["strat"]; rel = np.array(m["rmse"]) / A
    Ts = m["cpu_quiet"] * (rel.max() / 0.01) ** 2; Te = r["exact_cpu_quiet"] - r["search_cpu"]
    pl = r["pilot"]["strat"]; mA = np.abs(np.array(pl["mean_A"])); Vh = float((np.array(pl["var_A"]) / np.maximum(mA, 1e-12) ** 2).max())
    R.append(dict(geo=r["geometry"], cell=f"{r['geometry']} {r['strength']} {r['n']}", E=r["work"]["entries"], P=r["work"]["points"], Te=Te,
                  meas=0.01 * np.sqrt(Ts / Te), cs=pl["cpu_per_draw"], Vh=Vh))
ce = {g: np.median([q["Te"] / (q["P"] * q["E"]) for q in R if q["geo"] != g]) for g in {q["geo"] for q in R}}
pred = np.array([np.sqrt(q["cs"] * q["Vh"] / (ce[q["geo"]] * q["P"] * q["E"])) for q in R]); meas = np.array([q["meas"] for q in R])
lr = np.log(meas / pred)
print(f"{len(R)} pools, stratified estimator, held out (V and draw cost from the independent pilot, exact cost constant from other geometries):")
print(f"  measured / predicted break-even: median {np.exp(np.median(lr)):.2f}, 10-90% [{np.exp(np.quantile(lr, .1)):.2f}, {np.exp(np.quantile(lr, .9)):.2f}]; "
      f"within a factor 2: {np.mean(np.abs(lr) < np.log(2)):.0%}; within 3: {np.mean(np.abs(lr) < np.log(3)):.0%}; correlation of logs {np.corrcoef(np.log(pred), np.log(meas))[0, 1]:.2f}")
x, y = np.log(pred), np.log(meas); print(f"  fit log measured = {np.polyfit(x, y, 1)[0]:.2f} log predicted {np.polyfit(x, y, 1)[1]:+.2f}")
for g in sorted(ce):
    s = [l for q, l in zip(R, lr) if q["geo"] == g]; print(f"  {g}: c_e from other geometries {ce[g]:.2e}; measured/predicted median {np.exp(np.median(s)):.2f}, within x2 {np.mean(np.abs(np.array(s)) < np.log(2)):.0%}")
json.dump([dict(cell=q["cell"], geo=q["geo"], pred=float(p), meas=float(m)) for q, p, m in zip(R, pred, meas)], open("breakeven_heldout.json", "w"))

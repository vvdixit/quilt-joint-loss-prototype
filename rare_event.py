"""
Paper 2: classical rare-event simulation for random-network contagion -- the rival QAE must beat.

Model (boundary3.py, kind "rand"): n countries, earthquake level 0..4 (cap), base rate L_i, size mix w_i; country i's
event rate is L_i (1 + beta * #damaged countries it is linked to), 2 random long-range links each; T = 3 years.
Targets: a1 = P(all n exhausted), a2 = P(at least ceil(n/2) exhausted).

Estimators, all unbiased:
  MC   crude Monte Carlo (Gillespie).
  IS   importance sampling: per-country rate boost theta_i and a tilted size mix, tuned by multilevel cross-entropy;
       likelihood ratio  prod_events (1/theta_i)(w_k / w~_k)  x  exp( int_0^T (R~ - R) dt ).
  SPL  fixed-effort multilevel splitting on total damage h = sum_i x_i, levels from a pilot run.
Reported per estimator: estimate, relative variance per sample (IS) or per run (SPL), mean events simulated per
path, and the number of paths (or path-equivalents) needed for 10% relative error.  Exact references: dense
exponentiation (n <= 8).
"""
import numpy as np, math, time, sys
from tn_mps import M_of, D, L_K, L_T, lam_K, lam_T
from boundary3 import couplings, dense_state
T = 3.0; C = D - 1

def params(n, seed=1):
    L = np.array([L_K if i % 2 == 0 else L_T for i in range(n)])
    W = np.array([lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)])        # [n, 4] sizes 1..4
    return L, W, couplings(n, "rand", seed)

def exact_targets(n, beta):
    p = dense_state(n, beta, "rand"); cnt = sum(np.meshgrid(*[(np.arange(D) == C).astype(int)] * n, indexing="ij"))
    return p[cnt == n].sum(), p[cnt >= math.ceil(n / 2)].sum()

def simulate(n, beta, L, W, c, theta, Wt, N, rng, need_stats=False):
    """N paths under proposal (theta: [n] rate boosts, Wt: [n,4] size mix); returns final states, log LR, stats."""
    X = np.zeros((N, n), np.int8); t = np.zeros(N); logLR = np.zeros(N); act = np.ones(N, bool)
    ev_cnt = np.zeros((N, n)); int_r = np.zeros((N, n)); k_cnt = np.zeros((N, n, 4)); events = np.zeros(N)
    logw = np.log(W); logwt = np.log(Wt); cumWt = np.cumsum(Wt, axis=1)
    while act.any():
        idx = np.nonzero(act)[0]; x = X[idx]
        dmg = (x >= 1).astype(float); r = L[None, :] * (1 + beta * dmg @ c.T) * (x < C)
        rt = r * theta[None, :]; R = r.sum(1); Rt = rt.sum(1)
        done0 = Rt <= 0
        dt = np.where(done0, np.inf, rng.exponential(1 / np.where(done0, 1.0, Rt)))
        end = t[idx] + dt >= T
        span = np.where(end, T - t[idx], dt)
        logLR[idx] += (Rt - R) * span
        if need_stats: int_r[idx] += r * span[:, None]
        fin = idx[end]; act[fin] = False
        go = ~end
        if not go.any(): break
        gi = idx[go]; rtg = rt[go]; cum = np.cumsum(rtg, axis=1); u = rng.random(len(gi)) * cum[:, -1]
        i = np.minimum((cum < u[:, None]).sum(1), n - 1)
        k = np.minimum((cumWt[i] < rng.random(len(gi))[:, None]).sum(1), 3)            # size index 0..3 -> 1..4 steps
        logLR[gi] += -np.log(theta[i]) + logw[i, k] - logwt[i, k]
        X[gi, i] = np.minimum(X[gi, i] + k + 1, C); t[gi] += dt[go]; events[gi] += 1
        if need_stats: ev_cnt[gi, i] += 1; k_cnt[gi, i, k] += 1
    return X, logLR, events, (ev_cnt, int_r, k_cnt)

def score(X, target):
    ex = (X == C).sum(1); return ex if target == "all" else ex

def hit(X, target, n):
    ex = (X == C).sum(1); return ex == n if target == "all" else ex >= math.ceil(n / 2)

def cross_entropy(n, beta, L, W, c, target, rng, N=20000, rho=0.05, iters=12):
    theta = np.ones(n); Wt = W.copy(); goal = n if target == "all" else math.ceil(n / 2)
    for it in range(iters):
        X, logLR, ev, (ec, ir, kc) = simulate(n, beta, L, W, c, theta, Wt, N, rng, need_stats=True)
        s = (X == C).sum(1) + X.sum(1) / (4 * n + 1)                                    # exhausted count, ties by damage
        gamma = min(np.quantile(s, 1 - rho), goal)
        elite = s >= gamma; w = np.exp(logLR - logLR[elite].max()) * elite
        if w.sum() == 0: break
        num = (w[:, None] * ec).sum(0); den = (w[:, None] * ir).sum(0)
        theta = np.clip(np.where(den > 0, num / np.maximum(den, 1e-300), theta), 1.0, 1e4)
        kw = (w[:, None, None] * kc).sum(0); tot = kw.sum(1, keepdims=True)
        Wt = np.where(tot > 0, 0.5 * kw / np.maximum(tot, 1e-300) + 0.5 * W, W)        # damped update
        Wt = np.maximum(Wt, 1e-6); Wt /= Wt.sum(1, keepdims=True)
        if gamma >= goal and it >= 3: break
    return theta, Wt

def is_estimate(n, beta, L, W, c, target, theta, Wt, N, rng, batch=50000):
    Ys = []; evs = []
    for b in range(0, N, batch):
        X, logLR, ev, _ = simulate(n, beta, L, W, c, theta, Wt, min(batch, N - b), rng)
        Ys.append(np.where(hit(X, target, n), np.exp(logLR), 0.0)); evs.append(ev)
    Y = np.concatenate(Ys); a = Y.mean(); relvar = Y.var() / a ** 2 if a > 0 else np.inf
    return a, relvar, np.concatenate(evs).mean(), Y.std() / np.sqrt(len(Y)) / a

def splitting(n, beta, L, W, c, target, rng, N=5000, levels=None):
    """fixed-effort splitting on total damage h; returns estimate and events simulated."""
    goal_h = 4 * n if target == "all" else None
    th1 = np.ones(n)
    def run_from(X0, t0, level):
        X = X0.copy(); t = t0.copy(); ev = 0
        h0 = X.sum(1) if target == "all" else (X == C).sum(1)
        reached = h0 >= level; act = ~reached                      # entrance states may already overshoot this level
        while act.any():
            idx = np.nonzero(act)[0]; x = X[idx]
            dmg = (x >= 1).astype(float); r = L[None, :] * (1 + beta * dmg @ c.T) * (x < C); R = r.sum(1)
            done0 = R <= 0; dt = np.where(done0, np.inf, rng.exponential(1 / np.where(done0, 1.0, R)))
            end = t[idx] + dt >= T; act[idx[end]] = False
            go = ~end
            if not go.any(): break
            gi = idx[go]; cum = np.cumsum(r[go], axis=1); u = rng.random(len(gi)) * cum[:, -1]
            i = np.minimum((cum < u[:, None]).sum(1), n - 1)
            k = np.minimum((np.cumsum(W, 1)[i] < rng.random(len(gi))[:, None]).sum(1), 3)
            X[gi, i] = np.minimum(X[gi, i] + k + 1, C); t[gi] += dt[go]; ev += len(gi)
            h = X[gi].sum(1) if target == "all" else (X[gi] == C).sum(1)
            up = h >= level; reached[gi[up]] = True; act[gi[up]] = False
        return X, t, reached, ev
    X = np.zeros((N, n), np.int8); t = np.zeros(N); est = 1.0; events = 0
    for lev in levels:
        Xe, te, ok, ev = run_from(X, t, lev); events += ev; p = ok.mean()
        if p == 0: return 0.0, events
        est *= p; pick = rng.choice(np.nonzero(ok)[0], N); X, t = Xe[pick], te[pick]
    return est, events

def pilot_levels(n, beta, L, W, c, target, rng, N=5000, p_target=0.15):
    """adaptive levels: each the (1 - p_target) quantile of the running maximum of h."""
    goal = 4 * n if target == "all" else math.ceil(n / 2)
    levels = []; X = np.zeros((N, n), np.int8); t = np.zeros(N); cur = 0
    while cur < goal and len(levels) < 60:
        Xs, logLR, ev, _ = simulate(n, beta, L, W, c, np.ones(n), W, N, rng)       # forward from zero (pilot only)
        h = Xs.sum(1) if target == "all" else (Xs == C).sum(1)
        cand = max(cur + 1, int(np.quantile(h, 1 - p_target)))
        if cand <= cur or cand >= goal: levels.append(goal); break
        levels.append(cand); cur = cand
        break
    # simple geometric fill-in between the first adaptive level and the goal
    first = levels[0] if levels else 1
    if first < goal:
        step = max(1, (goal - first) // max(1, int(round(math.log(1e-12) / math.log(p_target))) // 2))
        levels = list(range(first, goal, step)) + [goal]
    return sorted(set(levels))

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "validate"
    rng = np.random.default_rng(0)
    if part == "validate":
        print("random-network contagion, T = 3 years: rare-event estimators against exact dense values", flush=True)
        for n in (6, 8):
            for beta in (1.0, 3.0):
                L, W, c = params(n); a1, a2 = exact_targets(n, beta)
                for target, a in (("all", a1), ("half", a2)):
                    t0 = time.time(); th, Wt = cross_entropy(n, beta, L, W, c, target, rng); tce = time.time() - t0
                    t0 = time.time(); est, rv, ev, rse = is_estimate(n, beta, L, W, c, target, th, Wt, 200_000, rng); tis = time.time() - t0
                    print(f"n={n} beta={beta} {target:4s}: exact {a:.4e} | IS {est:.4e} (rel.SE {rse:.1%}, z {(est-a)/(rse*est):+.2f}) "
                          f"relvar {rv:.2e} -> {rv/0.01:.1e} paths @10%, {ev:.1f} events/path [CE {tce:.0f}s, IS {tis:.0f}s] | "
                          f"crude MC would need {(1-a)/a/0.01:.1e} paths", flush=True)

def split_levels(n, target, step=2):
    goal = 4 * n if target == "all" else math.ceil(n / 2)
    return list(range(step, goal, step)) + [goal] if target == "all" else list(range(1, goal + 1))

def splitting_study(n, beta, L, W, c, target, rng, N=2000, R=20):
    levels = split_levels(n, target); ests = []; evs = []
    for r in range(R):
        e, ev = splitting(n, beta, L, W, c, target, rng, N=N, levels=levels); ests.append(e); evs.append(ev)
    ests = np.array(ests); a = ests.mean(); rv_run = ests.var(ddof=1) / a ** 2 if a > 0 else np.inf
    ev_run = np.mean(evs); runs10 = rv_run / 0.01
    return a, ests.std(ddof=1) / np.sqrt(R) / a, rv_run, ev_run, runs10 * ev_run, len(levels)

if __name__ == "__main__" and part == "split":
    for n in (6, 8):
        L, W, c = params(n); a1, a2 = exact_targets(n, 1.0)
        t0 = time.time(); a, rse, rv, ev, ev10, m = splitting_study(n, 1.0, L, W, c, "all", rng)
        print(f"splitting n={n} beta=1 all: exact {a1:.4e} | estimate {a:.4e} (rel.SE {rse:.1%}, z {(a-a1)/(rse*a):+.2f}); {m} levels x 2000 paths; "
              f"relvar per run {rv:.2f}; events per run {ev:.0f}; events for 10% {ev10:.1e} [{time.time()-t0:.0f}s]", flush=True)

if __name__ == "__main__" and part == "scale":
    print("importance sampling vs pool size, random-network contagion, beta = 1, T = 3, target P(all exhausted)", flush=True)
    print(f"{'n':>3s} {'estimate':>11s} {'rel.SE':>7s} {'relvar':>9s} {'paths@10%':>10s} {'events/path':>11s} {'us/path':>8s} "
          f"{'crude MC paths@10%':>18s} {'QAE queries@10% (k=50)':>22s}", flush=True)
    for n in (6, 8, 10, 12, 16, 20, 25, 30):
        L, W, c = params(n); t0 = time.time(); th, Wt = cross_entropy(n, 1.0, L, W, c, "all", rng, N=20000)
        t1 = time.time(); a, rv, ev, rse = is_estimate(n, 1.0, L, W, c, "all", th, Wt, 200_000, rng); tis = time.time() - t1
        print(f"{n:3d} {a:11.3e} {rse:7.1%} {rv:9.2e} {rv/0.01:10.1e} {ev:11.1f} {tis/2e5*1e6:8.1f} {(1-a)/a/0.01:18.2e} "
              f"{50/(0.1*math.sqrt(a)):22.2e}   (CE {t1-t0:.0f}s)", flush=True)

if __name__ == "__main__" and part == "splitscale":
    print("splitting vs pool size, beta = 1, target P(all exhausted); 20 independent runs of 2000 paths per level", flush=True)
    print(f"{'n':>3s} {'estimate':>11s} {'rel.SE':>7s} {'relvar/run':>10s} {'levels':>6s} {'s/run':>7s} {'runs@10%':>8s} {'s @10%':>9s}", flush=True)
    for n in (6, 8, 10, 12, 16, 20, 25, 30):
        L, W, c = params(n); t0 = time.time()
        a, rse, rv, ev, ev10, m = splitting_study(n, 1.0, L, W, c, "all", rng, N=2000, R=20); dt = (time.time() - t0) / 20
        print(f"{n:3d} {a:11.3e} {rse:7.1%} {rv:10.2f} {m:6d} {dt:7.2f} {max(rv/0.01, 1):8.1f} {max(rv/0.01, 1)*dt:9.2f}", flush=True)

if __name__ == "__main__" and part == "splitscale2":
    print("splitting vs pool size, beta = 1, target P(all exhausted); 50 independent runs of 10,000 paths per level", flush=True)
    print(f"{'n':>3s} {'estimate':>11s} {'rel.SE':>7s} {'relvar/run':>10s} {'levels':>6s} {'s/run':>7s} {'runs@10%':>8s} {'s @10%':>9s}", flush=True)
    for n in (10, 12, 16, 20, 25, 30):
        L, W, c = params(n); t0 = time.time()
        a, rse, rv, ev, ev10, m = splitting_study(n, 1.0, L, W, c, "all", rng, N=10000, R=50); dt = (time.time() - t0) / 50
        print(f"{n:3d} {a:11.3e} {rse:7.1%} {rv:10.2f} {m:6d} {dt:7.2f} {max(rv/0.01, 1):8.1f} {max(rv/0.01, 1)*dt:9.2f}", flush=True)

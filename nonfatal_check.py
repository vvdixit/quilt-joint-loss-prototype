"""Non-fatal shocks reduce exactly to fatal ones (Poisson marking; complexity.mark_nonfatal).
A non-fatal shock moves each region it hits, independently, with probability hit[i] (by the region's own severity law)
and leaves it unmoved otherwise.  Check: exact elimination on the marked pool against dense exp(tG) of the original
non-fatal generator, on random pools (caps 1-4, own events, 1-4 shocks of 1-3 regions, hit probabilities 0.2-1)."""
import itertools, math
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply
from complexity import Pool, tw_solve, tw_alloc, mark_nonfatal, dense_targets

def dense_nonfatal(caps, own, sev, shocks, t, unit):
    shape = [c + 1 for c in caps]; N = math.prod(shape); idx = lambda x: int(np.ravel_multi_index(x, shape)); n = len(caps)
    Q = lil_matrix((N, N))
    for x in itertools.product(*[range(s) for s in shape]):
        j = idx(x)
        for i in range(n):
            for k, w in enumerate(sev[i], start=1):
                y = list(x); y[i] = min(x[i] + k, caps[i]); Q[idx(y), j] += own[i] * w
            Q[j, j] -= own[i]
        for S, mu, hit in shocks:
            outs = [[(0, 1 - hit[i])] + [(k, hit[i] * w) for k, w in enumerate(sev[i], start=1)] for i in S]
            for combo in itertools.product(*outs):
                pr = math.prod(q for _, q in combo); y = list(x)
                for i, (k, _) in zip(S, combo): y[i] = min(x[i] + k, caps[i])
                Q[idx(y), j] += mu * pr
            Q[j, j] -= mu
    p0 = np.zeros(N); p0[0] = 1
    return expm_multiply(Q.tocsc() * t, p0).reshape(shape)

if __name__ == "__main__":
    rng = np.random.default_rng(11); worst = {"all": 0, "count": 0, "loss": 0, "alloc": 0}
    for trial in range(30):
        n = int(rng.integers(2, 5)); caps = [int(rng.choice([1, 2, 3, 4])) for _ in range(n)]; unit = list(rng.integers(1, 4, n))
        sev = [rng.dirichlet(np.ones(c)) for c in caps]; own = list(rng.uniform(0.02, 0.4, n))
        nf = []
        for _ in range(int(rng.integers(1, 5))):
            S = sorted(rng.choice(n, size=int(rng.integers(1, min(n, 3) + 1)), replace=False).tolist())
            nf.append((S, float(rng.uniform(0.05, 0.4)), {i: float(rng.uniform(0.2, 1.0)) for i in S}))
        fatal = [sh for S, mu, hit in nf for sh in mark_nonfatal(S, mu, hit)]
        pool = Pool(caps, own, sev, fatal, t=3.0, unit=unit)
        ref = dense_targets(pool, dense_nonfatal(caps, own, sev, nf, 3.0, unit))   # dense of the ORIGINAL non-fatal model
        for tg in ("all", "count", "loss"):
            r = np.atleast_1d(tw_solve(pool, tg)[0]).ravel(); worst[tg] = max(worst[tg], float(np.max(np.abs(r - np.atleast_1d(ref[tg])))))
        p, w, _ = tw_alloc(pool); worst["alloc"] = max(worst["alloc"], float(np.max(np.abs(w - ref["alloc"]))))
    print("non-fatal shocks by Poisson marking vs dense exp(tG) of the non-fatal generator, 30 random pools:")
    print("  max absolute difference:", {k: f"{v:.1e}" for k, v in worst.items()})

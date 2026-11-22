"""
Exact reproduction of the ADB Quantum Challenge benchmark model
(Kyrgyz Republic / Tajikistan disaster relief bond, 3-year term),
plus the four classical sampling baselines described in the brief.
"""
import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc, t as student_t

# ---------------------------------------------------------------- inputs
TAILS = {  # annual EQ payout exceedance probs: >=25%, >=50%, >=75%, 100%
    "KGZ": [0.03883, 0.02331, 0.01790, 0.01184],
    "TJK": [0.03925, 0.01743, 0.01332, 0.01043],
}
COND = {"TJK|KGZ": 0.075, "KGZ|TJK": 0.074}
Q_RAIN = 0.02
PRINCIPAL = 80e6

SCENARIOS = {
    "adb-base":         dict(m=1.0, rain_mult=1.0, rain_share=0.25, eq_lim=70e6, rain_lim=10e6),
    "adb-independent":  dict(m=0.0, rain_mult=1.0, rain_share=0.00, eq_lim=70e6, rain_lim=10e6),
    "adb-common-shock": dict(m=2.0, rain_mult=1.0, rain_share=0.25, eq_lim=70e6, rain_lim=10e6),
    "adb-rain-stress":  dict(m=1.0, rain_mult=2.0, rain_share=0.25, eq_lim=70e6, rain_lim=10e6),
    "adb-rain-cover":   dict(m=1.0, rain_mult=1.0, rain_share=0.25, eq_lim=60e6, rain_lim=20e6),
}

REFERENCE = {  # Table 5 of the brief
    "adb-base":         (10.06e6, 0.04414, 0.01205, 282_355, 0.000032),
    "adb-independent":  (10.06e6, 0.02716, 0.00719, 171_266, 0.000004),
    "adb-common-shock": (10.06e6, 0.05053, 0.01607, 385_043, 0.000044),
    "adb-rain-stress":  (11.17e6, 0.07046, 0.01322, 306_286, 0.000069),
    "adb-rain-cover":   (9.97e6,  0.04414, 0.00700, 170_927, 0.000032),
}


# ---------------------------------------------------------------- model
def compound_poisson_rates(t):
    t1, t2, t3, t4 = t
    p0, p1, p2, p3 = 1 - t1, t1 - t2, t2 - t3, t3 - t4
    Lam = -np.log(p0)
    l1 = p1 / p0
    l2 = p2 / p0 - l1**2 / 2
    l3 = p3 / p0 - l1 * l2 - l1**3 / 6
    l4 = Lam - l1 - l2 - l3
    return Lam, np.array([l1, l2, l3, l4])


def annual_eq_distribution(m):
    """25-state CTMC -> annual joint distribution of (a, b) quarter steps."""
    L1, lam1 = compound_poisson_rates(TAILS["KGZ"])
    L2, lam2 = compound_poisson_rates(TAILS["TJK"])
    c = m * 0.5 * (COND["TJK|KGZ"] * L1 + COND["KGZ|TJK"] * L2)
    w1, w2 = lam1 / L1, lam2 / L2

    idx = lambda a, b: 5 * a + b
    G = np.zeros((25, 25))
    for a in range(5):
        for b in range(5):
            s = idx(a, b)
            for k in range(1, 5):
                G[s, idx(min(a + k, 4), b)] += (L1 - c) * w1[k - 1]
                G[s, idx(a, min(b + k, 4))] += (L2 - c) * w2[k - 1]
                for j in range(1, 5):
                    G[s, idx(min(a + k, 4), min(b + j, 4))] += c * w1[k - 1] * w2[j - 1]
    np.fill_diagonal(G, 0)
    np.fill_diagonal(G, -G.sum(axis=1))
    return expm(G)[0].reshape(5, 5), c


def annual_rain_distribution(rain_mult, rain_share):
    mu = -np.log(1 - Q_RAIN) * rain_mult
    mu1 = mu2 = mu
    cr = rain_share * min(mu1, mu2)
    P00 = np.exp(-(mu1 + mu2 - cr))
    P10 = np.exp(-mu2) - P00
    P01 = np.exp(-mu1) - P00
    P11 = 1 - P00 - P10 - P01
    return np.array([[P00, P01], [P10, P11]])  # index [r1, r2]


def annual_state_distribution(sc):
    eq, c = annual_eq_distribution(sc["m"])
    rain = annual_rain_distribution(sc["rain_mult"], sc["rain_share"])
    # state (a, b, r1, r2) -> shape (5,5,2,2)
    return np.einsum("ab,rs->abrs", eq, rain)


def term_distribution(annual, years=3):
    """Exact convolution with capping at (4,4,1,1)."""
    term = np.zeros_like(annual)
    term[0, 0, 0, 0] = 1.0
    A, B, R1, R2 = np.indices(annual.shape)
    for _ in range(years):
        new = np.zeros_like(term)
        for (a, b, r1, r2), p in np.ndenumerate(term):
            if p == 0:
                continue
            a2 = np.minimum(a + A, 4); b2 = np.minimum(b + B, 4)
            r12 = np.minimum(r1 + R1, 1); r22 = np.minimum(r2 + R2, 1)
            np.add.at(new, (a2, b2, r12, r22), p * annual)
        term = new
    return term


def losses(sc):
    A, B, R1, R2 = np.indices((5, 5, 2, 2))
    L1 = sc["eq_lim"] * A / 4 + sc["rain_lim"] * R1
    L2 = sc["eq_lim"] * B / 4 + sc["rain_lim"] * R2
    return L1, L2


def targets_from_distribution(term, sc):
    L1, L2 = losses(sc)
    L = L1 + L2
    return np.array([
        (term * L).sum(),
        term[(L1 > 0) & (L2 > 0)].sum(),
        term[L > PRINCIPAL].sum(),
        (term * np.maximum(L - PRINCIPAL, 0)).sum(),
        term[(L1 == PRINCIPAL) & (L2 == PRINCIPAL)].sum(),
    ])


TARGET_NAMES = ["E[L] (USD)", "P(both pay)", "P(L>80m)", "E[(L-80m)+] (USD)", "P(both exhausted)"]


# ---------------------------------------------------------------- samplers
class PathSampler:
    """Term = path of 3 annual states; all baselines share this machinery."""

    def __init__(self, sc, seed=0):
        self.sc = sc
        self.annual = annual_state_distribution(sc).ravel()
        self.cdf = np.cumsum(self.annual)
        self.rng = np.random.default_rng(seed)
        self.L1, self.L2 = (x.ravel() for x in losses(sc))
        self.L = self.L1 + self.L2
        self.p0 = self.annual[0]

    def _state(self, u):
        return np.searchsorted(self.cdf, u, side="right").clip(0, 99)

    def _path_targets(self, states):  # states: (N, 3) flat state indices
        a = np.minimum((states // 20).sum(axis=1), 4)
        b = np.minimum(((states // 4) % 5).sum(axis=1), 4)
        r1 = np.minimum(((states // 2) % 2).sum(axis=1), 1)
        r2 = np.minimum((states % 2).sum(axis=1), 1)
        sc = self.sc
        L1 = sc["eq_lim"] * a / 4 + sc["rain_lim"] * r1
        L2 = sc["eq_lim"] * b / 4 + sc["rain_lim"] * r2
        L = L1 + L2
        return np.stack([L, (L1 > 0) & (L2 > 0), L > PRINCIPAL,
                         np.maximum(L - PRINCIPAL, 0),
                         (L1 == PRINCIPAL) & (L2 == PRINCIPAL)], axis=1).astype(float)

    def monte_carlo(self, N):
        u = self.rng.random((N, 3))
        return self._path_targets(self._state(u)).mean(axis=0)

    def sobol(self, N, scrambles=8):
        ests = []
        for _ in range(scrambles):
            eng = qmc.Sobol(d=3, scramble=True, seed=self.rng)
            u = eng.random(N // scrambles)
            ests.append(self._path_targets(self._state(u)).mean(axis=0))
        ests = np.array(ests)
        return ests.mean(axis=0), ests.std(axis=0, ddof=1) / np.sqrt(scrambles)

    def stratified(self, N):
        """Strata by first year with any payout (1,2,3); no-payout paths = 0."""
        p0 = self.p0
        est = np.zeros(5)
        nonzero_cdf = np.cumsum(self.annual[1:]) / (1 - p0)
        for k in (1, 2, 3):
            n = N // 3
            w = p0 ** (k - 1) * (1 - p0)
            u = self.rng.random((n, 3))
            states = self._state(u)
            states[:, :k - 1] = 0                                   # zero years before k
            states[:, k - 1] = np.searchsorted(nonzero_cdf, u[:, k - 1], side="right").clip(0, 98) + 1
            est += w * self._path_targets(states).mean(axis=0)
        return est

    def importance(self, N):
        """Proposal = 0.5*true + 0.5*(true tilted by principal loss)."""
        tilt = self.annual * self.L
        tilt /= tilt.sum()
        q = 0.5 * self.annual + 0.5 * tilt
        qcdf = np.cumsum(q)
        u = self.rng.random((N, 3))
        states = np.searchsorted(qcdf, u, side="right").clip(0, 99)
        w = np.prod(self.annual[states] / q[states], axis=1)
        return (self._path_targets(states) * w[:, None]).mean(axis=0)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    print("=== EXACT MODEL vs ADB REFERENCE (Table 5) ===")
    for name, sc in SCENARIOS.items():
        term = term_distribution(annual_state_distribution(sc))
        est = targets_from_distribution(term, sc)
        ref = REFERENCE[name]
        print(f"\n{name}")
        for tn, e, r in zip(TARGET_NAMES, est, ref):
            if "USD" in tn:
                print(f"  {tn:22s} model={e:14,.0f}   ref={r:14,.0f}")
            else:
                print(f"  {tn:22s} model={e:12.4%}   ref={r:12.4%}")

    base = SCENARIOS["adb-base"]
    annual = annual_state_distribution(base)
    print(f"\nP(no EQ payout either country, 1 yr) = {annual_eq_distribution(1.0)[0][0,0]:.2%}  (brief: 92.62%)")
    print(f"P(no payout of any kind, 1 yr)       = {annual[0,0,0,0]:.2%}  (brief: 89.40%)")

    print("\n=== CLASSICAL BASELINES, adb-base, budget N = 100,000 paths ===")
    exact = targets_from_distribution(term_distribution(annual), base)
    N = 100_000
    s = PathSampler(base, seed=42)
    rows = {
        "Monte Carlo": s.monte_carlo(N),
        "Scrambled Sobol": s.sobol(N)[0],
        "Stratified": s.stratified(N),
        "Importance": s.importance(N),
    }
    print(f"{'target':22s} {'exact':>12s} " + " ".join(f"{k:>16s}" for k in rows))
    for i, tn in enumerate(TARGET_NAMES):
        fmt = (lambda v: f"{v:16,.0f}") if "USD" in tn else (lambda v: f"{v:16.4%}")
        print(f"{tn:22s} {fmt(exact[i]):>12s} " + " ".join(fmt(v[i]) for v in rows.values()))

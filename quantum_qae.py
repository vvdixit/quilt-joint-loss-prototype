"""
Lightweight quantum prototype: amplitude estimation of rare joint-tail targets
for the ADB Kyrgyz/Tajik disaster relief bond model.

Part A  Faithful statevector simulation of the oracle construction:
          A      = P (x) P (x) P          three 7-qubit registers, one per year,
                                           each loaded with the ANNUAL state distribution
          S_chi  = payout oracle          flips phase of 3-year paths where target holds
                                           (capped sums + payout computed reversibly;
                                            modelled here as a classical phase oracle)
          Q      = A S_0 A^dag S_chi       Grover iterate
        Verifies  P(good | Q^k A |0>) = sin^2((2k+1) theta)  with sin^2(theta) = exact target.
        No classical convolution is used anywhere in the quantum part.

Part B  Iterative Quantum Amplitude Estimation (Grinko, Gacon, Zoufal, Woerner 2021)
        run on the verified amplitude, vs Monte Carlo / importance sampling at equal
        oracle budget.  Optional depolarising noise per Grover iteration.
"""
import numpy as np
from adb_model import (SCENARIOS, annual_state_distribution, term_distribution,
                       targets_from_distribution, PathSampler, PRINCIPAL, TARGET_NAMES)

D = 128  # 7 qubits per annual register (100 states used)


# ---------------------------------------------------------------- Part A: statevector engine
def decode(idx):
    """flat annual index -> (a, b, r1, r2); indices >= 100 are unused."""
    return idx // 20, (idx // 4) % 5, (idx // 2) % 2, idx % 2


def good_mask(sc, target):
    """Boolean mask over 128^3 three-year paths where the target indicator is 1."""
    i = np.arange(D)
    a, b, r1, r2 = decode(i)
    valid = i < 100
    A = np.minimum(a[:, None, None] + a[None, :, None] + a[None, None, :], 4)
    B = np.minimum(b[:, None, None] + b[None, :, None] + b[None, None, :], 4)
    R1 = np.minimum(r1[:, None, None] + r1[None, :, None] + r1[None, None, :], 1)
    R2 = np.minimum(r2[:, None, None] + r2[None, :, None] + r2[None, None, :], 1)
    L1 = sc["eq_lim"] * A / 4 + sc["rain_lim"] * R1
    L2 = sc["eq_lim"] * B / 4 + sc["rain_lim"] * R2
    V = valid[:, None, None] & valid[None, :, None] & valid[None, None, :]
    if target == "both_exhausted":
        return V & (L1 == PRINCIPAL) & (L2 == PRINCIPAL)
    if target == "loss_exceeds":
        return V & (L1 + L2 > PRINCIPAL)
    if target == "joint_attach":
        return V & (L1 > 0) & (L2 > 0)
    raise ValueError(target)


class GroverEngine:
    def __init__(self, sc, target):
        p = annual_state_distribution(sc).ravel()
        psi = np.zeros(D); psi[:100] = np.sqrt(p)
        v = np.eye(D)[0] - psi                      # Householder: U|0> = |psi>
        self.U = np.eye(D) - 2 * np.outer(v, v) / (v @ v)
        self.good = good_mask(sc, target)

    def _apply(self, M, state):                     # M (x) M (x) M on all three registers
        for ax in range(3):
            state = np.moveaxis(np.tensordot(M, state, axes=([1], [ax])), 0, ax)
        return state

    def A(self):
        s = np.zeros((D, D, D)); s[0, 0, 0] = 1.0
        return self._apply(self.U, s)

    def Q(self, state):
        state = np.where(self.good, -state, state)  # S_chi
        state = self._apply(self.U.T, state)        # A^dag
        state[0, 0, 0] *= -1                        # S_0 (phase on |0>)
        state = self._apply(self.U, state)          # A
        return -state

    def p_good(self, state):
        return float((state[self.good] ** 2).sum())


# ---------------------------------------------------------------- Part B: IQAE
def iqae(a_true, eps, alpha=0.05, shots=100, min_ratio=2, noise=0.0, rng=None):
    """
    Iterative QAE on an ideal (or depolarised) Grover iterate with sin^2(theta)=a_true.
    noise: depolarising probability per application of Q (per Grover iteration).
    Returns (estimate, (a_lo, a_hi), total_oracle_queries, rounds).
    Oracle queries counted as applications of A: Q^k A costs 2k+1.
    """
    rng = rng or np.random.default_rng()
    theta_true = np.arcsin(np.sqrt(a_true))
    T = int(np.ceil(np.log2(np.pi / (8 * eps))))          # max rounds
    eps_a = np.sqrt(np.log(2 * T / alpha) / (2 * shots))  # Hoeffding half-width per round
    th_l, th_u = 0.0, np.pi / 2
    k, upper = 0, True
    queries, rounds, max_k = 0, 0, 0

    def find_next_k(k, th_l, th_u):
        K_old = 4 * k + 2
        K_max = int(np.floor(np.pi / (th_u - th_l)))
        K = K_max - (K_max - 2) % 4                        # largest K = 4k'+2 <= K_max
        while K >= min_ratio * K_old:
            q_l, q_u = K * th_l, K * th_u
            if np.floor(q_l / np.pi) == np.floor(q_u / np.pi):
                return (K - 2) // 4, (np.floor(q_l / np.pi) % 2 == 0)
            K -= 4
        return k, upper

    while th_u - th_l > 2 * eps and rounds < 10 * T:
        k, upper = find_next_k(k, th_l, th_u)
        K = 4 * k + 2
        # measurement probability of the objective qubit after Q^k A
        p = np.sin((2 * k + 1) * theta_true) ** 2
        if noise > 0:
            surv = (1 - noise) ** k
            p = surv * p + (1 - surv) * 0.5
        a_hat = rng.binomial(shots, p) / shots
        queries += shots * (2 * k + 1); rounds += 1; max_k = max(max_k, k)
        a_min, a_max = max(0.0, a_hat - eps_a), min(1.0, a_hat + eps_a)
        if upper:
            phi_min, phi_max = np.arccos(1 - 2 * a_min), np.arccos(1 - 2 * a_max)
        else:
            phi_min, phi_max = 2 * np.pi - np.arccos(1 - 2 * a_max), 2 * np.pi - np.arccos(1 - 2 * a_min)
        base = 2 * np.pi * np.floor(K * th_l / (2 * np.pi))
        th_l, th_u = max(th_l, (base + phi_min) / K), min(th_u, (base + phi_max) / K)
        if th_u < th_l:                                   # noise-induced inconsistency
            th_l, th_u = th_u, th_l
    est = np.sin((th_l + th_u) / 2) ** 2
    return est, (np.sin(th_l) ** 2, np.sin(th_u) ** 2), queries, rounds, max_k


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    import time
    sc = SCENARIOS["adb-base"]
    exact = targets_from_distribution(term_distribution(annual_state_distribution(sc)), sc)
    targets = {"both_exhausted": exact[4], "loss_exceeds": exact[2], "joint_attach": exact[1]}

    print("=== PART A: statevector verification of oracle + Grover iterate (21 qubits) ===")
    for tgt, ref in targets.items():
        eng = GroverEngine(sc, tgt)
        t0 = time.time()
        s = eng.A(); a = eng.p_good(s); theta = np.arcsin(np.sqrt(a))
        print(f"\n{tgt:15s}  a = <good|A|0>^2 = {a:.6e}   exact convolution = {ref:.6e}   "
              f"rel.diff = {abs(a-ref)/ref:.1e}")
        print(f"   k   P(good | Q^k A|0>)    sin^2((2k+1)theta)")
        for k in range(6):
            if k: s = eng.Q(s)
            print(f"  {k:2d}   {eng.p_good(s):.6e}        {np.sin((2*k+1)*theta)**2:.6e}")
        print(f"   ({time.time()-t0:.1f}s)")

    print("\n=== PART B: IQAE vs classical at equal oracle budget, adb-base ===")
    rng = np.random.default_rng(1)
    for tgt, ref in targets.items():
        print(f"\n--- {tgt}: exact = {ref:.4e}")
        print(f"{'method':14s}{'eps':>10s}{'queries':>12s}{'rounds':>8s}{'max k':>8s}{'estimate':>14s}{'rel.err':>10s}{'CI half-width':>15s}")
        for rel_eps in (0.3, 0.1, 0.03, 0.01):
            # d a / d theta = sin(2 theta) ~ 2 sqrt(a): |da| <= rel_eps*a  <=>  eps_theta = rel_eps*a/(4 sqrt(a))
            eps = rel_eps * ref / (4 * np.sqrt(ref))
            est, ci, q, rounds, mk = iqae(ref, eps, rng=rng)
            # record max k
            print(f"{'IQAE':14s}{rel_eps:>10.0%}{q:>12,d}{rounds:>8d}{mk:>8d}{est:>14.4e}{abs(est-ref)/ref:>10.1%}{(ci[1]-ci[0])/2/ref:>15.1%}")
        # classical at matching budgets
        sampler = PathSampler(sc, seed=1)
        col = {"both_exhausted": 4, "loss_exceeds": 2, "joint_attach": 1}[tgt]
        for N in (10_000, 100_000, 1_000_000):
            mc = np.array([PathSampler(sc, seed=r).monte_carlo(N)[col] for r in range(10)])
            im = np.array([PathSampler(sc, seed=r).importance(N)[col] for r in range(10)])
            rm = lambda x: np.sqrt(((x - ref) ** 2).mean()) / ref
            print(f"{'Monte Carlo':14s}{'':>10s}{N:>12,d}{'':>8s}{'':>8s}{mc.mean():>14.4e}{rm(mc):>10.1%}   (RMSE over 10 runs)")
            print(f"{'Importance':14s}{'':>10s}{N:>12,d}{'':>8s}{'':>8s}{im.mean():>14.4e}{rm(im):>10.1%}   (RMSE over 10 runs)")

    print("\n=== NOISE SENSITIVITY: both_exhausted, target rel.err 10%, depolarising prob per Grover iteration ===")
    ref = targets["both_exhausted"]; eps = 0.1 * ref / (4 * np.sqrt(ref))
    for noise in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2):
        errs = []
        for r in range(5):
            est, ci, q, rounds, mk = iqae(ref, eps, noise=noise, rng=np.random.default_rng(r))
            errs.append(abs(est - ref) / ref)
        print(f"  noise={noise:.0e}   median rel.err = {np.median(errs):8.1%}   queries ~ {q:,d}   max k = {mk}")

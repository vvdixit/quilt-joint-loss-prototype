"""
What the joint tail means for the Kyrgyz-Tajik bond's own decisions (proposal Sec 2, 'What this means for the bond').
Exact three-year law for each of the brief's five scenarios (adb_model; reproduces all 25 reference values).  Per scenario:
expected payout, chance both countries are paid, chance the pool pays more than USD 80m, chance both exhaust, the 99.5%
TVaR of the pooled payout, the sum of the two standalone 99.5% TVaRs (each country's capped payout on its own) and the
diversification benefit 1 - pooled / standalone sum (the capital saved by pooling).  Also the investor's view: expected loss
as a share of the USD 160m principal (what simple spread rules key on) against the chance of losing more than half.
Run: python3 bond_decisions.py > bond_decisions.txt
"""
import numpy as np
from adb_model import SCENARIOS, annual_state_distribution, term_distribution, losses, PRINCIPAL

def tvar(vals, probs, a=0.995):
    o = np.argsort(vals); v, p = vals[o], probs[o]; F = np.cumsum(p); i = int(np.argmax(F >= a))
    tail = (F[i] - a) * v[i] + (v[i + 1:] * p[i + 1:]).sum()
    return tail / (1 - a)

print("USD m; three-year term; exact")
print(f"{'scenario':17s} {'E[L]':>6s} {'EL/160m':>8s} {'P(both paid)':>13s} {'P(L>80m)':>9s} {'P(both exh.)':>13s} {'P(L>=120m)':>11s} | {'TVaR pooled':>11s} {'standalone sum':>15s} {'diversif.':>9s}")
for nm, sc in SCENARIOS.items():
    term = term_distribution(annual_state_distribution(sc)); L1, L2 = losses(sc); L = (L1 + L2).ravel() / 1e6; t = term.ravel()
    l1, l2 = L1.ravel() / 1e6, L2.ravel() / 1e6
    pooled = tvar(L, t); sa = tvar(l1, t) + tvar(l2, t)
    el = (L * t).sum()
    print(f"{nm:17s} {el:6.2f} {100 * el / 160:7.2f}% {t[(l1 > 0) & (l2 > 0)].sum():13.4f} {t[L > 80].sum():9.4f} {t[(l1 == 80) & (l2 == 80)].sum():13.2e} {t[L >= 120].sum():11.2e} | "
          f"{pooled:11.1f} {sa:15.1f} {100 * (1 - pooled / sa):8.1f}%")

"""
Per-query cost of the oracle a variance-based quantum mean estimator needs on the conditional value g(K) w(K)
(Annex A16; Phase 2 go/no-go).  Construction estimate, not a circuit.  Given the shared-event count registers K:
  - each site's capped count K_i = min(sum of its shared counts, cap): adders, b_K-bit;
  - its level law v_i(K_i) (cap + 1 entries of b bits) by table lookup (QROM, Babbush et al. 2018: about entries Toffoli);
  - the loss law by sequential convolution over sites: each step multiplies-and-adds the running vector (length grows to
    the pool's maximum loss in USD 2.5m units) by the site's cap + 1 levels; one b-bit multiply-add ~ b^2 Toffoli (schoolbook;
    Gidney 2019 windowing would cut it by a small factor);
  - g = tail sum above the threshold; the tilt weight w(K) by a log-domain sum; the rotation angle arcsin sqrt by a
    piecewise polynomial (~ 5 b^2 Toffoli);
  - everything uncomputed (x2); 4 T per Toffoli.
Compared with the plain path loader's T per Grover step (quantum_scaling.txt; regional sharing).
Run: python3 qme_oracle_cost.py > qme_oracle_cost.txt
"""
import re
src = open("two_peril_scaling.py").read(); exec(src.split('print("n = 2 check')[0])
plain = {}
for l in open("quantum_scaling.txt"):
    t = l.split(); m = (int(t[1]), float(t[6])) if l.startswith("regional") else None
    if m: plain[m[0]] = m[1]
print("b = bits per probability; Toffoli and T per oracle query (compute + uncompute)")
print(f"{'n':>4s} {'sites':>6s} {'loss levels':>11s} {'mult-adds':>10s} | {'b':>3s} {'Toffoli':>10s} {'T':>10s} | plain loader T/step {'ratio':>7s}")
for n in (2, 5, 10, 20, 50, 100):
    P = pool(n, "regional"); ell, mac = 1, 0
    for i in range(P.n):
        mac += ell * (P.caps[i] + 1); ell += P.caps[i] * P.unit[i]
    for b in (24, 32):
        tof = mac * b * b + P.n * (P.caps[i] + 1) * b + len(P.shocks) * 8 + ell * b + 5 * b * b
        tof *= 2; T = 4 * tof
        pl = plain.get(n)
        print(f"{n:4d} {P.n:6d} {ell:11d} {mac:10.3g} | {b:3d} {tof:10.3g} {T:10.3g} | {pl if pl else float('nan'):10.3g} {T / pl if pl else float('nan'):7.0f}")

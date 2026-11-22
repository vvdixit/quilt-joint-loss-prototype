import numpy as np, math, time
from scipy.linalg import expm
from tn_mps import *
def annual_with_regional(n, c_all, tol=1e-13, mmax=8):
    psi = annual_mps(n, tol=tol)
    ws = [lam_K / L_K if i % 2 == 0 else lam_T / L_T for i in range(n)]; Ms = [M_of(w) for w in ws]
    coef = np.array([np.exp(-c_all) * c_all**m / math.factorial(m) for m in range(mmax + 1)])
    new = []
    for i in range(n):
        A = psi.A[i]; l, _, r = A.shape
        Ws = np.array([np.linalg.matrix_power(Ms[i], m) for m in range(mmax + 1)])
        if i == 0:   B = np.einsum("moi,lis->loms", Ws * coef[:, None, None], A).reshape(l, D, (mmax + 1) * r)
        elif i == n - 1: B = np.einsum("moi,lis->mlos", Ws, A).reshape((mmax + 1) * l, D, r)
        else:        B = np.einsum("moi,lis,mp->mlops", Ws, A, np.eye(mmax + 1)).reshape((mmax + 1) * l, D, (mmax + 1) * r)
        new.append(B)
    psi.A = new; psi.compress(tol); return psi
if __name__ == "__main__":
    # validate n=2 against dense
    n=2; c_all=3*C_PAIR; ws=[lam_K/L_K, lam_T/L_T]; Ms=[M_of(w) for w in ws]; E=np.eye(25); e0=np.zeros(25); e0[0]=1
    p_dense = expm(c_all*(np.kron(Ms[0],Ms[1])-E)) @ expm(C_PAIR*(np.kron(Ms[0],Ms[1])-E)) @ expm((L_T-C_PAIR)*(np.kron(np.eye(5),Ms[1])-E)) @ expm((L_K-C_PAIR)*(np.kron(Ms[0],np.eye(5))-E)) @ e0
    psi = annual_with_regional(2, c_all)
    p_mps = np.array([[psi.contract_product([np.eye(5)[a],np.eye(5)[b]]) for b in range(5)] for a in range(5)]).ravel()
    print("n=2 check: dense vs MPS max abs diff =", np.abs(p_dense-p_mps).max())
    print("\nall-country regional event (rate 3x pair rate) on top of pairwise sharing:")
    print(f"{'n':>3s} {'chi_ann':>7s} {'chi_term':>8s} {'time':>7s} {'P(all exhausted)':>17s} {'pairwise only':>14s}")
    for n in (2, 4, 8, 12, 16):
        t0=time.time(); p1=annual_with_regional(n, 3*C_PAIR); term=p1
        for _ in range(2): term=capped_convolve(term,p1)
        allx=term.contract_product([np.array([0,0,0,0,1.])]*n); ref=term_targets(n)['all_exh']
        print(f"{n:3d} {p1.max_bond:7d} {term.max_bond:8d} {time.time()-t0:6.2f}s {allx:17.4e} {ref:14.4e}")

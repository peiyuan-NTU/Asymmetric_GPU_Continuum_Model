"""Two-valley spectrum via TRS: eig of valley K' at q == eig of valley K at -q.
Combine {eig(q)} U {eig(-q)} to get both valleys; check degeneracies vs ML."""
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix

tag, i, j = "TTG_8_25", 8, 25
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"])
m = TTLGModel(true_theta_list(i, j), max_k=3, grid_search=24, scales=scales)
Ksc = (2*b1s+b2s)/3
pts = {"Gamma": np.zeros(2), "K": Ksc}

ML = {"Gamma": [-0.7, -0.7, -0.7, -0.7], "K": [-3.1, -3.1]}


def eig_at(q):
    d0 = dirac_matrix(m.pos, m.prefac, q)
    return eigsh((xb[0]*m.M_aa+xb[1]*m.M_ab+xb[2]*d0).tocsc(), k=16, sigma=1e-5,
                 which="LM", return_eigenvectors=False).real


for nm, q in pts.items():
    e1 = eig_at(q)               # valley K
    e2 = eig_at(-q)              # valley K' (= valley K at -q by TRS)
    both = np.sort(np.concatenate([e1, e2]))
    near1 = np.sort(e1[np.argsort(np.abs(e1))[:4]]) * 1000
    nearB = np.sort(both[np.argsort(np.abs(both))[:6]]) * 1000
    print(f"=== {nm} ===  ML near0: {ML[nm]}")
    print(f"  1 valley near0 (meV): {np.round(near1,1)}")
    print(f"  2 valley near0 (meV): {np.round(nearB,1)}")

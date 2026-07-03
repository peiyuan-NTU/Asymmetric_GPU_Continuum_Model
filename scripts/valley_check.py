"""Test the single-valley hypothesis: the continuum (valley K) Dirac cone folds to
supercell Γ; the ML K-point cone may be the K'-valley one. By TRS, valley-K' at +q
== valley-K at -q. So evaluate the (valley-K) continuum at -K_sc: if a Dirac touching
appears there, the ML K-cone is the other valley."""
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

tag, i, j, max_k = "TTG_8_25", 8, 25, 3
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
m = TTLGModel(tag_theta_list(i, j), max_k=max_k, grid_search=20)

Ksc = (2 * b1s + b2s) / 3
pts = {"Gamma(0)": np.zeros(2), "+K_sc": Ksc, "-K_sc (=K')": -Ksc,
       "+M": b1s / 2, "-M": -b1s / 2}
for name, q in pts.items():
    d0 = dirac_matrix(m.pos, m.prefac, q)
    e = eigsh((xb[0]*m.M_aa + xb[1]*m.M_ab + xb[2]*d0).tocsc(), k=16, sigma=1e-5,
              which="LM", return_eigenvectors=False).real
    e = np.sort(e[np.argsort(np.abs(e))[:6]])
    print(f"{name:14s} near-0 (meV): {np.round(e*1000,1)}   min|E|={np.min(np.abs(e))*1000:.1f}")

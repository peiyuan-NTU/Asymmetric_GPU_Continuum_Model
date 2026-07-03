"""Robustness of the TTG_8_25 fit: is RMS converged in basis (max_k) and stable
across the energy window? Evaluates recipe and best-fit params; no refit."""
import time
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

HARTREE = 27.211386245988
tag, i, j = "TTG_8_25", 8, 25
RECIPE = (0.11, 0.11, 0.78)
BEST = (0.1137, 0.1045, 0.806)      # from max_k=3 fit
WINDOWS = (0.10, 0.15, 0.25)
K_STRIDE, NB = 10, 50


def parse_band(path):
    L = open(path).read().split("\n")
    chem = float(L[0].split()[2]); ns = int(L[2]); ii = 3 + ns
    ks, Es = [], []
    while ii < len(L):
        if not L[ii].strip():
            ii += 1; continue
        h = L[ii].split()
        if len(h) == 4:
            ks.append([float(x) for x in h[1:]]); Es.append(np.array(L[ii + 1].split(), float)); ii += 2
        else:
            ii += 1
    return np.array(ks), np.array(Es), chem


def nn(a, b):
    b = np.sort(b)
    idx = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    return np.minimum(np.abs(a - b[idx]), np.abs(a - b[idx - 1]))


ks, Es, chem = parse_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E_ml = (Es - chem) * HARTREE
R = np.loadtxt(f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
b1s, b2s = R[0, :2], R[1, :2]
theta_list = tag_theta_list(i, j)
sel = list(range(0, E_ml.shape[0], K_STRIDE))


def chamfer_windows(evlist):
    out = {}
    for W in WINDOWS:
        tot, cnt = 0.0, 0
        for ik, e in zip(sel, evlist):
            ml = E_ml[ik][np.abs(E_ml[ik]) < W]; co = e[np.abs(e) < W]
            if len(ml) == 0 or len(co) == 0:
                continue
            tot += np.sum(nn(ml, co)**2) + np.sum(nn(co, ml)**2); cnt += len(ml) + len(co)
        out[W] = 1000 * np.sqrt(tot / max(cnt, 1))
    return out


for mk in (3, 4):
    t0 = time.time()
    m = TTLGModel(theta_list, max_k=mk, grid_search=20)
    D0 = [dirac_matrix(m.pos, m.prefac, q) for q in ks[sel, :2] @ np.array([b1s, b2s])]
    ev_rec, ev_best = [], []
    for d0 in D0:
        ev_rec.append(eigsh((RECIPE[0]*m.M_aa+RECIPE[1]*m.M_ab+RECIPE[2]*d0).tocsc(), k=NB, sigma=4e-3, which="LM", return_eigenvectors=False).real)
        ev_best.append(eigsh((BEST[0]*m.M_aa+BEST[1]*m.M_ab+BEST[2]*d0).tocsc(), k=NB, sigma=4e-3, which="LM", return_eigenvectors=False).real)
    cr, cb = chamfer_windows(ev_rec), chamfer_windows(ev_best)
    print(f"max_k={mk} ndof={m.N}  ({time.time()-t0:.0f}s)")
    for W in WINDOWS:
        print(f"    |E|<{W:.2f}:  recipe={cr[W]:6.1f}   best={cb[W]:6.1f} meV")

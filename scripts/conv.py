"""Basis (max_k) convergence of low-energy bands, to pick a fast basis for fitting."""
import time
import numpy as np
import scipy.io as sio
from ttlg_continuum import TTLGModel, tag_theta_list

tag = "TTG_2_12"
ref = sio.loadmat(f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat")
b1s, b2s = ref["b1_super"].ravel(), ref["b2_super"].ravel()
theta_list = tag_theta_list(2, 12)
w_aa = w_ab = 0.11
vfc = 0.78


def lowE(e, n=16):
    return np.sort(e[np.argsort(np.abs(e))[:n]])


prev = None
for mk in (2, 3, 4):
    t0 = time.time()
    m = TTLGModel(theta_list, max_k=mk, grid_search=20)
    q_list, pt = m.kpath(b1s, b2s, 50)
    # eval at Gamma and K, 30 eigs near 0
    eG = m.eigs_at(q_list[0], w_aa, w_ab, vfc, num_eigs=30, sigma=4e-3)
    eK = m.eigs_at(q_list[100], w_aa, w_ab, vfc, num_eigs=30, sigma=4e-3)
    dt = time.time() - t0
    print(f"\nmax_k={mk}  ndof={m.N}  dim={2*m.N}  build+2evals={dt:.1f}s")
    print("  Gamma lowE:", np.round(lowE(eG, 10), 4))
    print("  K     lowE:", np.round(lowE(eK, 10), 4))
    if prev is not None:
        dG = np.abs(lowE(eG, 10) - prev[0]).max()
        print(f"  Δ(Gamma low10) vs max_k={mk-1}: {dG:.4f} eV")
    prev = (lowE(eG, 10), lowE(eK, 10))

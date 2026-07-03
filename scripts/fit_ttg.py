"""Fit continuum parameters (w_aa, w_ab, vfc) to ML/DFT bands for one TTG_i_j.

Objective: at each k-point, compare the n_match bands CLOSEST to charge neutrality
(|E| smallest) in ML and in continuum, sorted, index-by-index. This matched-band
metric is robust -- unlike one-sided nearest-neighbour it cannot be gamed by making
the continuum spectrum dense, and it penalises wrong band counts / wrong velocity.

Speed: geometry + per-k Dirac D0 built once; each iteration only assembles
H = w_aa*M_aa + w_ab*M_ab + vfc*D0 and diagonalizes. Continuum evaluated at the
EXACT ML k-points.

Usage: python fit_ttg.py TTG_2_12 [max_k] [k_stride] [n_match] [nbands]
"""
import sys
import time
import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

HARTREE = 27.211386245988

tag = sys.argv[1] if len(sys.argv) > 1 else "TTG_2_12"
max_k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
k_stride = int(sys.argv[3]) if len(sys.argv) > 3 else 7
n_match = int(sys.argv[4]) if len(sys.argv) > 4 else 16
nbands = int(sys.argv[5]) if len(sys.argv) > 5 else 30
i, j = (int(x) for x in tag.replace("TTG_", "").split("_"))


def parse_openmx_band(path):
    lines = open(path).read().split("\n")
    chem = float(lines[0].split()[2]); nseg = int(lines[2]); ii = 3 + nseg
    ks, Es = [], []
    while ii < len(lines):
        if not lines[ii].strip():
            ii += 1; continue
        h = lines[ii].split()
        if len(h) == 4:
            ks.append([float(x) for x in h[1:]]); Es.append(np.array(lines[ii + 1].split(), float)); ii += 2
        else:
            ii += 1
    return np.array(ks), np.array(Es), chem


def innermost(e, n):
    return np.sort(e[np.argsort(np.abs(e))[:n]])


# --- ML bands + geometry ---
ks, Es, chem = parse_openmx_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E_ml = (Es - chem) * HARTREE
ref = sio.loadmat(f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat")
b1s, b2s = ref["b1_super"].ravel(), ref["b2_super"].ravel()
B = np.array([b1s, b2s])

theta_list = tag_theta_list(i, j)
t0 = time.time()
m = TTLGModel(theta_list, max_k=max_k, grid_search=20)
print(f"{tag}: theta12={abs(theta_list[0]):.2f} theta23={theta_list[2]:.2f} "
      f"max_k={max_k} ndof={m.N} (built {time.time()-t0:.1f}s)")

# --- fit k-points: precompute D0 + ML innermost-n targets ---
sel = list(range(0, E_ml.shape[0], k_stride))
q_sel = ks[sel, :2] @ B
D0_list = [dirac_matrix(m.pos, m.prefac, q) for q in q_sel]
ml_in = [innermost(E_ml[ik], n_match) for ik in sel]
print(f"fit on {len(sel)} k-points, matching innermost {n_match} bands per k")

Maa, Mab = m.M_aa, m.M_ab
ncall = [0]


def residuals(x):
    w_aa, w_ab, vfc = x
    res = []
    for D0, mlin in zip(D0_list, ml_in):
        H = (w_aa * Maa + w_ab * Mab + vfc * D0).tocsc()
        e = eigsh(H, k=nbands, sigma=4e-3, which="LM", return_eigenvectors=False).real
        res.append(mlin - innermost(e, n_match))
    res = np.concatenate(res)
    ncall[0] += 1
    print(f"  eval {ncall[0]:3d}  w_aa={x[0]:.4f} w_ab={x[1]:.4f} vfc={x[2]:.4f}  "
          f"RMS={1000*np.sqrt(np.mean(res**2)):.1f} meV", flush=True)
    return res


x0 = np.array([0.11, 0.11, 0.78])
r0 = residuals(x0)
t0 = time.time()
out = least_squares(residuals, x0, bounds=([0.0, 0.0, 0.4], [0.18, 0.18, 1.2]),
                    method="trf", diff_step=0.05, xtol=1e-3, ftol=1e-3, max_nfev=60)
print(f"\nDONE in {time.time()-t0:.0f}s")
print(f"best params: w_aa={out.x[0]:.4f}  w_ab={out.x[1]:.4f}  vfc={out.x[2]:.4f}")
print(f"final RMS = {1000*np.sqrt(np.mean(out.fun**2)):.1f} meV "
      f"(start {1000*np.sqrt(np.mean(r0**2)):.1f} meV)")
np.savez(f"/tmp/{tag}_fit.npz", x=out.x, x0=x0, theta_list=theta_list,
         b1s=b1s, b2s=b2s, max_k=max_k, n_match=n_match, nbands=nbands)
print(f"saved /tmp/{tag}_fit.npz")

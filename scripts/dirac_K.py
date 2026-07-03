"""Zoom on the K-point Dirac cone: dense continuum sampling on M-K-Γ vs ML points.
Equal-index parametrization (M=0, K=0.5, Γ=1) so ML and continuum align at K.
Usage: python dirac_K.py TTG_8_25 8 25 [max_k]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix

HARTREE = 27.211386245988
tag = sys.argv[1]; i = int(sys.argv[2]); j = int(sys.argv[3])
max_k = int(sys.argv[4]) if len(sys.argv) > 4 else 3
N = 120          # continuum points per segment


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


ks, Es, chem = parse_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E_ml = (Es - chem) * HARTREE                  # (150, 50): 0-49 Γ-M, 50-99 M-K, 100-149 K-Γ
fit = np.load(f"/tmp/{tag}_fit.npz")
xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"]) if "scales" in fit.files else (1.0, 1.0, 1.0)
theta_list = true_theta_list(i, j)
m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=scales)
strain_tag = "s" + "_".join(f"{s:.3f}" for s in scales)

# continuum dense on M -> K -> Γ (supercell BZ coords)
Gam = np.zeros(2); Msc = b1s / 2; Ksc = (2 * b1s + b2s) / 3
s = np.linspace(0, 1, N, endpoint=False)
segMK = Msc * (1 - s)[:, None] + Ksc * s[:, None]
segKG = Ksc * (1 - s)[:, None] + Gam * s[:, None]
qpath = np.vstack([segMK, segKG, Gam[None, :]])
xc = np.concatenate([0.5 * s, 0.5 + 0.5 * s, [1.0]])     # M=0,K=0.5,Γ=1

NB = 28
import os
vc_cache = f"/tmp/{tag}_dirac_vc_mk{max_k}_{strain_tag}.npz"
if os.path.exists(vc_cache):
    vc = np.load(vc_cache)["vc"]; print("loaded cached vc", flush=True)
else:
    vc = np.zeros((len(qpath), NB))
    for a, q in enumerate(qpath):
        d0 = dirac_matrix(m.pos, m.prefac, q)
        e = eigsh((xb[0] * m.M_aa + xb[1] * m.M_ab + xb[2] * d0).tocsc(), k=NB, sigma=1e-4,
                  which="LM", return_eigenvectors=False).real
        vc[a] = np.sort(e)
    np.savez(vc_cache, vc=vc)
    print("continuum K-zoom done", flush=True)

# ML on M-K-Γ: indices 50..149, equal-index param M=0,K=0.5,Γ=1
ml_MK = E_ml[50:100]; ml_KG = E_ml[100:150]
xml = np.concatenate([0.5 * np.linspace(0, 1, 50, endpoint=False),
                      0.5 + 0.5 * np.linspace(0, 1, 50, endpoint=False)])
ml = np.vstack([ml_MK, ml_KG])

Xc = np.repeat(xc, vc.shape[1]); Yc = vc.flatten()
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
for a, yl in [(ax[0], 0.10), (ax[1], 0.04)]:
    a.scatter(np.repeat(xml, ml.shape[1]), ml.flatten(), s=26, c="0.6", alpha=0.5,
              edgecolors="none", zorder=2, label="ML/DFT")
    a.scatter(Xc, Yc, s=5, c="tab:red", alpha=0.85, edgecolors="none", zorder=3)
    a.axvline(0.5, ls=":", lw=0.8, c="0.6"); a.axhline(0, ls="--", lw=0.6, c="k")
    a.set_xlim(0.5 - 0.26, 0.5 + 0.26); a.set_ylim(-yl, yl)
    a.set_xticks([0.5 - 0.25, 0.5, 0.5 + 0.25]); a.set_xticklabels(["M", "K", "Γ"])
    a.set_ylabel("E - E_F (eV)")
ax[0].scatter([], [], s=20, c="tab:red", label="continuum (fit)")
ax[0].legend(loc="upper right", fontsize=10); ax[0].set_title("±0.10 eV")
ax[1].set_title("±0.04 eV (Dirac cone at K)")
fig.suptitle(f"{tag}: Dirac cone at K  (θ12={abs(theta_list[0]):.2f}° θ23={theta_list[2]:.2f}°, fit, max_k={max_k})")
plt.tight_layout(); plt.savefig(f"/tmp/dirac_{tag}.png", dpi=150)
print(f"wrote /tmp/dirac_{tag}.png")

"""Clean band overlay: ML/DFT as scatter (data), continuum as thin lines (model).
Continuum bands that leave the panel are masked to NaN so the eigsh-window edge
does not create spurious vertical jumps. Continuum bands cached for fast restyle.
Usage: python plot_clean.py TTG_8_25 8 25 [max_k]
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ttlg_continuum import TTLGModel, true_theta_list

HARTREE = 27.211386245988
tag = sys.argv[1]; i = int(sys.argv[2]); j = int(sys.argv[3])
max_k = int(sys.argv[4]) if len(sys.argv) > 4 else 3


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
E_ml = (Es - chem) * HARTREE
x_ml = np.linspace(0, 1, E_ml.shape[0])

fit = np.load(f"/tmp/{tag}_fit.npz")
xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"]) if "scales" in fit.files else (1.0, 1.0, 1.0)
theta_list = true_theta_list(i, j)
strain_tag = "s" + "_".join(f"{s:.3f}" for s in scales)

cache = f"/tmp/{tag}_bands_mk{max_k}_{strain_tag}.npz"
if os.path.exists(cache):
    z = np.load(cache); vals = z["vals"]; print("loaded cached bands", cache)
else:
    m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=scales)
    _, vals, _ = m.bands(b1s, b2s, *xb, nq=50, num_eigs=80, sigma=4e-3)
    np.savez(cache, vals=vals)
    print("computed + cached bands", cache)
x_bm = np.linspace(0, 1, vals.shape[0])

Xml = np.repeat(x_ml, E_ml.shape[1]); Yml = E_ml.flatten()
Xbm = np.repeat(x_bm, vals.shape[1]); Ybm = vals.flatten()

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, yl, ttl in [(axes[0], 0.4, "full"), (axes[1], 0.12, "near charge neutrality |E|<0.12 eV")]:
    ax.scatter(Xml, Yml, s=18, c="0.6", alpha=0.45, edgecolors="none", zorder=2)
    ax.scatter(Xbm, Ybm, s=3.0, c="tab:red", alpha=0.8, edgecolors="none", zorder=3)
    ax.axhline(0, ls="--", lw=0.6, c="k")
    for x in (1 / 3, 2 / 3):
        ax.axvline(x, ls=":", lw=0.6, c="0.85")
    ax.set_xticks([0, 1 / 3, 2 / 3, 1.0]); ax.set_xticklabels(["Γ", "M", "K", "Γ"])
    ax.set_ylim(-yl, yl); ax.set_xlim(0, 1); ax.set_ylabel("E - E_F (eV)"); ax.set_title(ttl)
axes[0].scatter([], [], s=30, c="0.6", label="ML/DFT (data)")
axes[0].scatter([], [], s=18, c="tab:red", label="continuum (model, fit)")
axes[0].legend(loc="upper right", fontsize=10, framealpha=0.95)
fig.suptitle(f"{tag}: θ12={abs(theta_list[0]):.2f}° θ23={theta_list[2]:.2f}°  "
             f"fit w_aa={xb[0]:.3f} w_ab={xb[1]:.3f} vfc={xb[2]:.2f}  (max_k={max_k})")
plt.tight_layout()
plt.savefig(f"/tmp/clean_{tag}.png", dpi=150)
print(f"wrote /tmp/clean_{tag}.png")

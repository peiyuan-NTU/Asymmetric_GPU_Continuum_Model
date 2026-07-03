"""Three-way comparison: ML/DFT vs continuum(recipe) vs continuum(best-fit).
Reads /tmp/<tag>_fit.npz produced by fit_ttg.py.
Usage: python compare3.py TTG_2_12 [max_k]
"""
import sys
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ttlg_continuum import TTLGModel, tag_theta_list

HARTREE = 27.211386245988
tag = sys.argv[1] if len(sys.argv) > 1 else "TTG_2_12"
max_k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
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


fit = np.load(f"/tmp/{tag}_fit.npz")
x_best, x0 = fit["x"], fit["x0"]
b1s, b2s = fit["b1s"], fit["b2s"]
theta_list = tag_theta_list(i, j)

ks, Es, chem = parse_openmx_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E_ml = (Es - chem) * HARTREE
x_ml = np.linspace(0, 1, E_ml.shape[0])

m = TTLGModel(theta_list, max_k=max_k, grid_search=20)
print(f"{tag} max_k={max_k} ndof={m.N}")
_, vals_rec, _ = m.bands(b1s, b2s, *x0, nq=50, num_eigs=60, sigma=4e-3)
print("recipe done")
_, vals_fit, _ = m.bands(b1s, b2s, *x_best, nq=50, num_eigs=60, sigma=4e-3)
print("fit done")
x_bm = np.linspace(0, 1, vals_rec.shape[0])


def nn_rms(vals, window):
    errs = []
    for ik in range(E_ml.shape[0]):
        ikc = min(int(round(x_ml[ik] * (vals.shape[0] - 1))), vals.shape[0] - 1)
        for e in E_ml[ik][np.abs(E_ml[ik]) < window]:
            errs.append(np.min(np.abs(vals[ikc] - e)))
    return 1000 * np.sqrt(np.mean(np.square(errs)))


for W in (0.3, 0.4, 0.5):
    print(f"NN-RMS |E|<{W}: recipe={nn_rms(vals_rec,W):.1f}  fit={nn_rms(vals_fit,W):.1f} meV")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, yl, ttl in [(axes[0], 0.8, "full window"), (axes[1], 0.35, "low-energy zoom")]:
    ax.plot(x_ml, E_ml, ".", ms=2.6, color="0.5")
    ax.plot(x_bm, vals_rec, "-", lw=0.6, color="tab:red", alpha=0.55)
    ax.plot(x_bm, vals_fit, "-", lw=0.9, color="tab:blue", alpha=0.85)
    ax.axhline(0, ls="--", lw=0.6, color="k")
    for x in (1 / 3, 2 / 3):
        ax.axvline(x, ls=":", lw=0.6, color="0.7")
    ax.set_xticks([0, 1 / 3, 2 / 3, 1.0]); ax.set_xticklabels(["Γ", "M", "K", "Γ"])
    ax.set_ylim(-yl, yl); ax.set_ylabel("E - E_F (eV)"); ax.set_title(ttl)
axes[0].plot([], [], ".", color="0.5", label="ML/DFT")
axes[0].plot([], [], "-", color="tab:red", label=f"recipe ({x0[0]:.2f},{x0[1]:.2f},{x0[2]:.2f})")
axes[0].plot([], [], "-", color="tab:blue",
             label=f"fit ({x_best[0]:.3f},{x_best[1]:.3f},{x_best[2]:.3f})")
axes[0].legend(loc="upper right", fontsize=8)
fig.suptitle(f"{tag}: θ12={abs(theta_list[0]):.2f}° θ23={theta_list[2]:.2f}°  max_k={max_k} ndof={m.N}")
plt.tight_layout()
plt.savefig(f"/tmp/compare3_{tag}.png", dpi=140)
print(f"wrote /tmp/compare3_{tag}.png")

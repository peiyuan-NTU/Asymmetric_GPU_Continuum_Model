"""
Overlay ML/DFT bands (openmx.Band, GPU-Lanczos) vs existing MATLAB BM
supermoire continuum bands (*_bm_supermoire_bands.mat) for one TTG_i_j config.

Run on rack (has scipy + matplotlib). Produces /tmp/cmp_<tag>.png.
"""
import sys
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HARTREE = 27.211386245988

tag = sys.argv[1] if len(sys.argv) > 1 else "TTG_2_12"
band_path = f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band"
mat_path = f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat"


def parse_openmx_band(path):
    lines = open(path).read().split("\n")
    hdr = lines[0].split()
    nband, chem = int(hdr[0]), float(hdr[2])
    recip = np.array(lines[1].split(), float).reshape(3, 3)
    nseg = int(lines[2])
    i = 3 + nseg
    ks, Es = [], []
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        h = lines[i].split()
        if len(h) == 4:
            ks.append([float(h[1]), float(h[2]), float(h[3])])
            Es.append(np.array(lines[i + 1].split(), float))
            i += 2
        else:
            i += 1
    return np.array(ks), np.array(Es), chem, recip


def norm_arc(kxy):
    seg = np.linalg.norm(np.diff(kxy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    return arc / arc[-1]


# --- ML / DFT ---
ks, Es, chem, recip = parse_openmx_band(band_path)
E_ml = (Es - chem) * HARTREE
x_ml = np.linspace(0, 1, E_ml.shape[0])   # normalized point index (3 equal segments)

# --- BM continuum (.mat) ---
d = sio.loadmat(mat_path)
vals = np.array(d["vals"], float)
theta_list = np.array(d["theta_list"], float).ravel()
if np.abs(vals).max() > 50:     # looks like meV -> eV
    vals = vals / 1000.0
# BM charge-neutrality: center so middle of its spectrum sits at 0 (it already should)
x_bm = np.linspace(0, 1, vals.shape[0])

print("tag", tag)
print("theta_list (deg):", theta_list, " -> th12=%.2f th23=%.2f" % (
    abs(theta_list[1] - theta_list[0]), abs(theta_list[2] - theta_list[1])))
print("E_ml  range (eV):", round(E_ml.min(), 3), round(E_ml.max(), 3))
print("vals  range (eV):", round(vals.min(), 3), round(vals.max(), 3), "shape", vals.shape)

# --- overlay ---
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=False)
for ax, ylim, ttl in [(axes[0], 0.8, "full DFT window"), (axes[1], 0.25, "low-energy zoom")]:
    ax.plot(x_ml, E_ml, ".", ms=2.4, color="0.55")
    ax.plot(x_bm, vals, "-", lw=0.8, color="tab:red", alpha=0.8)
    ax.axhline(0, ls="--", lw=0.6, color="k")
    for x in [1 / 3, 2 / 3]:
        ax.axvline(x, ls=":", lw=0.6, color="0.7")
    ax.set_xticks([0, 1 / 3, 2 / 3, 1.0])
    ax.set_xticklabels(["Γ", "M", "K", "Γ"])
    ax.set_ylim(-ylim, ylim)
    ax.set_ylabel("E - E_F (eV)")
    ax.set_title(ttl)
axes[0].plot([], [], ".", color="0.55", label="ML/DFT (GPU-Lanczos)")
axes[0].plot([], [], "-", color="tab:red", label="BM recipe waa=wab=0.11 vf=0.78")
axes[0].legend(loc="upper right", fontsize=9)
th12 = abs(theta_list[1] - theta_list[0]); th23 = abs(theta_list[2] - theta_list[1])
fig.suptitle(f"{tag}:  θ12={th12:.2f}°  θ23={th23:.2f}°   (ML 50 bands vs BM 100 bands)")
plt.tight_layout()
out = f"/tmp/cmp_{tag}.png"
plt.savefig(out, dpi=140)
print("wrote", out)

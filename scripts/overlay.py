"""Overlay ML/DFT bands vs Python continuum bands on the same Gamma-M-K-Gamma path.
Usage: python overlay.py TTG_2_12 <max_k> <w_aa> <w_ab> <vfc>
Saves /tmp/overlay_<tag>.png and dumps arrays to /tmp/<tag>_cmp.npz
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
w_aa = float(sys.argv[3]) if len(sys.argv) > 3 else 0.11
w_ab = float(sys.argv[4]) if len(sys.argv) > 4 else 0.11
vfc = float(sys.argv[5]) if len(sys.argv) > 5 else 0.78
i, j = (int(x) for x in tag.replace("TTG_", "").split("_"))


def parse_openmx_band(path):
    lines = open(path).read().split("\n")
    hdr = lines[0].split()
    nband, chem = int(hdr[0]), float(hdr[2])
    nseg = int(lines[2])
    ii = 3 + nseg
    ks, Es = [], []
    while ii < len(lines):
        if not lines[ii].strip():
            ii += 1
            continue
        h = lines[ii].split()
        if len(h) == 4:
            ks.append([float(x) for x in h[1:]])
            Es.append(np.array(lines[ii + 1].split(), float))
            ii += 2
        else:
            ii += 1
    return np.array(ks), np.array(Es), chem


band_path = f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band"
ks, Es, chem = parse_openmx_band(band_path)
E_ml = (Es - chem) * HARTREE
x_ml = np.linspace(0, 1, E_ml.shape[0])

# continuum
ref = sio.loadmat(f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat")
b1s, b2s = ref["b1_super"].ravel(), ref["b2_super"].ravel()
theta_list = tag_theta_list(i, j)
m = TTLGModel(theta_list, max_k=max_k, grid_search=20)
print(f"{tag} max_k={max_k} ndof={m.N}  params w_aa={w_aa} w_ab={w_ab} vfc={vfc}")
q_list, vals, pt = m.bands(b1s, b2s, w_aa, w_ab, vfc, nq=50, num_eigs=60, sigma=4e-3, verbose=True)
x_bm = np.linspace(0, 1, vals.shape[0])

# nearest-neighbour RMS: for each ML band point within window, distance to nearest continuum band
W = 0.5
def nn_rms(window):
    errs = []
    for ik in range(E_ml.shape[0]):
        ikc = min(int(round(x_ml[ik] * (vals.shape[0] - 1))), vals.shape[0] - 1)
        mlb = E_ml[ik][np.abs(E_ml[ik]) < window]
        cb = vals[ikc]
        for e in mlb:
            errs.append(np.min(np.abs(cb - e)))
    return np.sqrt(np.mean(np.square(errs))), len(errs)

for W in (0.3, 0.5):
    r, n = nn_rms(W)
    print(f"  NN-RMS (|E|<{W}eV, {n} pts): {r*1000:.1f} meV")

np.savez(f"/tmp/{tag}_cmp.npz", x_ml=x_ml, E_ml=E_ml, x_bm=x_bm, vals=vals,
         theta_list=theta_list, b1s=b1s, b2s=b2s)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, yl, ttl in [(axes[0], 0.8, "full window"), (axes[1], 0.35, "low-energy zoom")]:
    ax.plot(x_ml, E_ml, ".", ms=2.4, color="0.55")
    ax.plot(x_bm, vals, "-", lw=0.7, color="tab:red", alpha=0.8)
    ax.axhline(0, ls="--", lw=0.6, color="k")
    for x in (1 / 3, 2 / 3):
        ax.axvline(x, ls=":", lw=0.6, color="0.7")
    ax.set_xticks([0, 1 / 3, 2 / 3, 1.0]); ax.set_xticklabels(["Γ", "M", "K", "Γ"])
    ax.set_ylim(-yl, yl); ax.set_ylabel("E - E_F (eV)"); ax.set_title(ttl)
axes[0].plot([], [], ".", color="0.55", label="ML/DFT")
axes[0].plot([], [], "-", color="tab:red", label=f"continuum (waa={w_aa},wab={w_ab},vfc={vfc})")
axes[0].legend(loc="upper right", fontsize=9)
fig.suptitle(f"{tag}: θ12={abs(theta_list[0]):.2f}° θ23={theta_list[2]:.2f}°  max_k={max_k} ndof={m.N}")
plt.tight_layout()
plt.savefig(f"/tmp/overlay_{tag}.png", dpi=140)
print("wrote /tmp/overlay_%s.png" % tag)

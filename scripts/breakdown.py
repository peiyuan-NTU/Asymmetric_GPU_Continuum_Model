"""BM breakdown map: Chamfer RMS (ML vs continuum, recipe params) vs twist angle,
across the whole TTG_i_j dataset. Quantifies where the BM continuum stops working.
Writes /tmp/breakdown.csv and /tmp/breakdown.png .
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

HARTREE = 27.211386245988
MAX_K, K_STRIDE, WIN, NB = 3, 10, 0.25, 40
RECIPE = (0.11, 0.11, 0.78)

CFG = [("ttg27", 2, 7), ("TTG_2_3", 2, 3), ("TTG_2_4", 2, 4), ("TTG_2_5", 2, 5),
       ("TTG_2_12", 2, 12), ("TTG_2_17", 2, 17), ("TTG_2_22", 2, 22), ("TTG_2_27", 2, 27),
       ("TTG_2_30", 2, 30), ("TTG_3_10", 3, 10), ("TTG_3_17", 3, 17), ("TTG_3_24", 3, 24),
       ("TTG_4_7", 4, 7), ("TTG_4_13", 4, 13), ("TTG_4_22", 4, 22), ("TTG_5_16", 5, 16),
       ("TTG_5_27", 5, 27), ("TTG_6_19", 6, 19), ("TTG_7_22", 7, 22), ("TTG_8_25", 8, 25)]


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


def chamfer_rms(tag, i, j):
    band = f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band"
    rlat = ("/home/peiyuan/ttg27_dft/diag_dft/rlat.dat" if tag == "ttg27"
            else f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
    if not (os.path.exists(band) and os.path.exists(rlat)):
        return None
    ks, Es, chem = parse_band(band)
    E_ml = (Es - chem) * HARTREE
    R = np.loadtxt(rlat); b1s, b2s = R[0, :2], R[1, :2]
    th = tag_theta_list(i, j)
    m = TTLGModel(th, max_k=MAX_K, grid_search=20)
    sel = list(range(0, E_ml.shape[0], K_STRIDE))
    tot, cnt = 0.0, 0
    for ik, q in zip(sel, ks[sel, :2] @ np.array([b1s, b2s])):
        d0 = dirac_matrix(m.pos, m.prefac, q)
        e = eigsh((RECIPE[0] * m.M_aa + RECIPE[1] * m.M_ab + RECIPE[2] * d0).tocsc(),
                  k=NB, sigma=4e-3, which="LM", return_eigenvectors=False).real
        ml = E_ml[ik][np.abs(E_ml[ik]) < WIN]
        co = e[np.abs(e) < WIN]
        if len(ml) == 0 or len(co) == 0:
            continue
        tot += np.sum(nn(ml, co)**2) + np.sum(nn(co, ml)**2); cnt += len(ml) + len(co)
    return dict(tag=tag, th12=abs(th[0]), th23=th[2], rms=1000 * np.sqrt(tot / max(cnt, 1)))


rows = []
for tag, i, j in CFG:
    t0 = time.time()
    r = chamfer_rms(tag, i, j)
    if r is None:
        print(f"SKIP {tag}"); continue
    rows.append(r)
    print(f"{tag:10s} th12={r['th12']:5.2f} th23={r['th23']:5.2f}  recipe-RMS={r['rms']:6.1f} meV  ({time.time()-t0:.0f}s)", flush=True)

with open("/tmp/breakdown.csv", "w") as f:
    f.write("tag,th12,th23,recipe_rms_meV\n")
    for r in rows:
        f.write(f"{r['tag']},{r['th12']:.3f},{r['th23']:.3f},{r['rms']:.1f}\n")

th23 = np.array([r["th23"] for r in rows])
th12 = np.array([r["th12"] for r in rows])
rms = np.array([r["rms"] for r in rows])
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sc = ax[0].scatter(th23, rms, c=th12, cmap="plasma", s=60)
for r in rows:
    ax[0].annotate(r["tag"].replace("TTG_", "").replace("ttg", ""), (r["th23"], r["rms"]), fontsize=6)
ax[0].set_xlabel("θ23 (deg)"); ax[0].set_ylabel("recipe Chamfer RMS (meV)")
ax[0].set_title("BM fit error vs θ23"); ax[0].grid(alpha=0.3)
ax[0].axvspan(0, 5, color="green", alpha=0.08)
plt.colorbar(sc, ax=ax[0], label="θ12 (deg)")
sc2 = ax[1].scatter(th12, rms, c=th23, cmap="viridis", s=60)
ax[1].set_xlabel("θ12 (deg)"); ax[1].set_ylabel("recipe Chamfer RMS (meV)")
ax[1].set_title("BM fit error vs θ12"); ax[1].grid(alpha=0.3)
ax[1].axvspan(0, 5, color="green", alpha=0.08)
plt.colorbar(sc2, ax=ax[1], label="θ23 (deg)")
plt.tight_layout(); plt.savefig("/tmp/breakdown.png", dpi=140)
print("wrote /tmp/breakdown.csv and /tmp/breakdown.png")

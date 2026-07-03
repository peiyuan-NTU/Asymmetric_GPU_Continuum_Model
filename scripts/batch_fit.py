"""Batch-fit continuum params (w_aa, w_ab, vfc) to ML bands for all TTG_i_j configs.

For each config: read geometry from its DFT supercell rlat.dat, parse ML bands,
build the continuum model (max_k), least-squares fit. Writes /tmp/batch_fit_results.csv
and a params-vs-angle figure /tmp/batch_fit_params.png.
"""
import os
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix, theta_of

HARTREE = 27.211386245988
MAX_K = 3
K_STRIDE = 10
WINDOW = 0.4
NBANDS = 24

# (tag, i, j, band_dir, rlat_path)
BASE = "/home/peiyuan/gpu_eig/scale_results_correctK"
CONFIGS = []
for (tag, i, j) in [("ttg27", 2, 7), ("TTG_2_3", 2, 3), ("TTG_2_4", 2, 4), ("TTG_2_5", 2, 5),
                    ("TTG_2_12", 2, 12), ("TTG_2_17", 2, 17), ("TTG_2_22", 2, 22), ("TTG_2_27", 2, 27),
                    ("TTG_2_30", 2, 30), ("TTG_3_10", 3, 10), ("TTG_3_17", 3, 17), ("TTG_3_24", 3, 24),
                    ("TTG_4_7", 4, 7), ("TTG_4_13", 4, 13), ("TTG_4_22", 4, 22), ("TTG_5_16", 5, 16),
                    ("TTG_5_27", 5, 27), ("TTG_6_19", 6, 19), ("TTG_7_22", 7, 22), ("TTG_8_25", 8, 25)]:
    band = f"{BASE}/{tag}/openmx.Band"
    if tag == "ttg27":
        rlat = "/home/peiyuan/ttg27_dft/diag_dft/rlat.dat"
    else:
        rlat = f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat"
    CONFIGS.append((tag, i, j, band, rlat))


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


def fit_one(tag, i, j, band_path, rlat_path):
    ks, Es, chem = parse_openmx_band(band_path)
    E_ml = (Es - chem) * HARTREE
    R = np.loadtxt(rlat_path)
    b1s, b2s = R[0, :2], R[1, :2]
    B = np.array([b1s, b2s])
    theta_list = tag_theta_list(i, j)

    m = TTLGModel(theta_list, max_k=MAX_K, grid_search=20)
    sel = list(range(0, E_ml.shape[0], K_STRIDE))
    q_sel = ks[sel, :2] @ B
    D0 = [dirac_matrix(m.pos, m.prefac, q) for q in q_sel]
    tgts = [E_ml[ik][np.abs(E_ml[ik]) < WINDOW] for ik in sel]
    Maa, Mab = m.M_aa, m.M_ab

    def resid(x):
        w_aa, w_ab, vfc = x
        res = []
        for d0, tgt in zip(D0, tgts):
            if len(tgt) == 0:
                continue
            H = (w_aa * Maa + w_ab * Mab + vfc * d0).tocsc()
            e = np.sort(eigsh(H, k=NBANDS, sigma=4e-3, which="LM", return_eigenvectors=False).real)
            idx = np.clip(np.searchsorted(e, tgt), 1, len(e) - 1)
            res.append(np.minimum(np.abs(tgt - e[idx]), np.abs(tgt - e[idx - 1])))
        return np.concatenate(res)

    x0 = np.array([0.11, 0.11, 0.78])
    r0 = resid(x0)
    out = least_squares(resid, x0, bounds=([0, 0, 0.4], [0.2, 0.2, 1.2]),
                        diff_step=0.05, xtol=1e-3, ftol=1e-3, max_nfev=40)
    rms0 = 1000 * np.sqrt(np.mean(r0**2))
    rms = 1000 * np.sqrt(np.mean(out.fun**2))
    return dict(tag=tag, i=i, j=j, th12=abs(theta_list[0]), th23=theta_list[2],
                ndof=m.N, w_aa=out.x[0], w_ab=out.x[1], vfc=out.x[2], rms0=rms0, rms=rms)


rows = []
for cfg in CONFIGS:
    tag = cfg[0]
    if not os.path.exists(cfg[3]):
        print(f"SKIP {tag}: no band file"); continue
    if not os.path.exists(cfg[4]):
        print(f"SKIP {tag}: no rlat {cfg[4]}"); continue
    t0 = time.time()
    try:
        r = fit_one(*cfg)
        rows.append(r)
        print(f"{tag:10s} th12={r['th12']:5.2f} th23={r['th23']:5.2f} | "
              f"w_aa={r['w_aa']:.4f} w_ab={r['w_ab']:.4f} vfc={r['vfc']:.3f} | "
              f"RMS {r['rms0']:.1f}->{r['rms']:.1f} meV ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        print(f"FAIL {tag}: {e}", flush=True)

# save CSV
with open("/tmp/batch_fit_results.csv", "w") as f:
    f.write("tag,i,j,th12,th23,ndof,w_aa,w_ab,vfc,rms0_meV,rms_meV\n")
    for r in rows:
        f.write(f"{r['tag']},{r['i']},{r['j']},{r['th12']:.3f},{r['th23']:.3f},{r['ndof']},"
                f"{r['w_aa']:.5f},{r['w_ab']:.5f},{r['vfc']:.4f},{r['rms0']:.1f},{r['rms']:.1f}\n")
print("wrote /tmp/batch_fit_results.csv")

# params vs angle figure
if rows:
    th12 = [r["th12"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, key, ttl in [(ax[0], "w_aa", "w_AA (eV)"), (ax[1], "w_ab", "w_AB (eV)"), (ax[2], "vfc", "v_F coef")]:
        a.scatter(th12, [r[key] for r in rows], c=[r["th23"] for r in rows], cmap="viridis")
        for r in rows:
            a.annotate(r["tag"].replace("TTG_", "").replace("ttg", ""), (r["th12"], r[key]), fontsize=6)
        a.set_xlabel("θ12 (deg)"); a.set_title(ttl); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("/tmp/batch_fit_params.png", dpi=140)
    print("wrote /tmp/batch_fit_params.png")

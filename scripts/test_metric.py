"""Consistency test of the matched-band objective across the theta23=13.17 family.
Fits a few configs with smoothly varying theta12; params should vary smoothly."""
import time
import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

HARTREE = 27.211386245988
MAX_K, K_STRIDE, WIN, NB = 3, 12, 0.30, 40
CONFIGS = [("TTG_2_12", 2, 12), ("TTG_2_5", 2, 5), ("TTG_2_4", 2, 4), ("TTG_2_3", 2, 3)]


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
    """nearest-neighbour distance from each element of a to set b."""
    b = np.sort(b)
    idx = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    return np.minimum(np.abs(a - b[idx]), np.abs(a - b[idx - 1]))


def fit(tag, i, j):
    ks, Es, chem = parse_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
    E_ml = (Es - chem) * HARTREE
    ref = sio.loadmat(f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat")
    b1s, b2s = ref["b1_super"].ravel(), ref["b2_super"].ravel()
    th = tag_theta_list(i, j)
    m = TTLGModel(th, max_k=MAX_K, grid_search=20)
    sel = list(range(0, E_ml.shape[0], K_STRIDE))
    D0 = [dirac_matrix(m.pos, m.prefac, q) for q in ks[sel, :2] @ np.array([b1s, b2s])]
    mlw = [E_ml[ik][np.abs(E_ml[ik]) < WIN] for ik in sel]   # ML bands in window
    Maa, Mab = m.M_aa, m.M_ab

    def res(x):
        r = []
        for d0, ml in zip(D0, mlw):
            e = eigsh((x[0] * Maa + x[1] * Mab + x[2] * d0).tocsc(), k=NB, sigma=4e-3,
                      which="LM", return_eigenvectors=False).real
            co = e[np.abs(e) < WIN]                            # continuum bands in window
            if len(co) == 0 or len(ml) == 0:
                continue
            # symmetric Chamfer: ML->continuum and continuum->ML
            r.append(nn(ml, co))
            r.append(nn(co, ml))
        return np.concatenate(r)

    x0 = np.array([0.11, 0.11, 0.78])
    r0 = res(x0)
    o = least_squares(res, x0, bounds=([0, 0, 0.4], [0.18, 0.18, 1.2]),
                      diff_step=0.05, xtol=2e-3, ftol=2e-3, max_nfev=35)
    return dict(tag=tag, th12=abs(th[0]), th23=th[2], w_aa=o.x[0], w_ab=o.x[1], vfc=o.x[2],
                rms0=1000 * np.sqrt(np.mean(r0**2)), rms=1000 * np.sqrt(np.mean(o.fun**2)))


print(f"{'tag':10s} {'th12':>6s} | {'w_aa':>7s} {'w_ab':>7s} {'vfc':>6s} | {'RMS0':>6s} -> {'RMS':>6s}")
for tag, i, j in CONFIGS:
    t0 = time.time()
    r = fit(tag, i, j)
    print(f"{r['tag']:10s} {r['th12']:6.2f} | {r['w_aa']:7.4f} {r['w_ab']:7.4f} {r['vfc']:6.3f} | "
          f"{r['rms0']:6.1f} -> {r['rms']:6.1f} meV  ({time.time()-t0:.0f}s)", flush=True)

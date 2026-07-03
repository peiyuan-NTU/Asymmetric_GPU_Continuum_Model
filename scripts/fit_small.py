"""Fit BM continuum to ML bands for a SMALL-angle TTG config (BM-valid regime).

Geometry from the DFT supercell rlat.dat. Robust scalar objective:
symmetric Chamfer distance (both ML->continuum and continuum->ML nearest-neighbour)
within an energy window near charge neutrality, minimized with Nelder-Mead
(handles variable band counts; not gameable by spectral density).

Produces a 3-way overlay ML vs recipe vs best-fit and saves params.

Usage: python fit_small.py TTG_8_25 8 25 [max_k] [window_eV]
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix

HARTREE = 27.211386245988
tag = sys.argv[1] if len(sys.argv) > 1 else "TTG_8_25"
i = int(sys.argv[2]); j = int(sys.argv[3])
max_k = int(sys.argv[4]) if len(sys.argv) > 4 else 3
WIN = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
scales = tuple(float(x) for x in sys.argv[6:9]) if len(sys.argv) > 8 else (1.0, 1.0, 1.0)
K_STRIDE = 10
NB = 40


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


# ML + geometry
band_path = f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band"
rlat = (f"/home/peiyuan/ttg27_dft/diag_dft/rlat.dat" if tag == "ttg27"
        else f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
ks, Es, chem = parse_band(band_path)
E_ml = (Es - chem) * HARTREE
R = np.loadtxt(rlat); b1s, b2s = R[0, :2], R[1, :2]
theta_list = true_theta_list(i, j)

t0 = time.time()
m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=scales)
print(f"{tag}: th12={abs(theta_list[0]):.2f} th23={theta_list[2]:.2f} "
      f"max_k={max_k} ndof={m.N} WIN={WIN} scales={scales} (built {time.time()-t0:.1f}s)", flush=True)

sel = list(range(0, E_ml.shape[0], K_STRIDE))
D0 = [dirac_matrix(m.pos, m.prefac, q) for q in ks[sel, :2] @ np.array([b1s, b2s])]
ml_w = [E_ml[ik][np.abs(E_ml[ik]) < WIN] for ik in sel]
Maa, Mab = m.M_aa, m.M_ab
nev = [0]


def chamfer(x):
    w_aa, w_ab, vfc = x
    tot, cnt = 0.0, 0
    for d0, ml in zip(D0, ml_w):
        if len(ml) == 0:
            continue
        e = eigsh((w_aa * Maa + w_ab * Mab + vfc * d0).tocsc(), k=NB, sigma=4e-3,
                  which="LM", return_eigenvectors=False).real
        co = e[np.abs(e) < WIN]
        if len(co) == 0:
            continue
        d1, d2 = nn(ml, co), nn(co, ml)
        tot += np.sum(d1**2) + np.sum(d2**2); cnt += len(d1) + len(d2)
    val = np.sqrt(tot / max(cnt, 1))
    nev[0] += 1
    if nev[0] % 10 == 0:
        print(f"  eval {nev[0]:3d}  ({x[0]:.4f},{x[1]:.4f},{x[2]:.3f})  RMS={1000*val:.1f} meV", flush=True)
    return val


x0 = np.array([0.11, 0.11, 0.78])
rms0 = chamfer(x0)
t0 = time.time()
res = minimize(chamfer, x0, method="Nelder-Mead",
               bounds=[(0, 0.18), (0, 0.18), (0.4, 1.2)],
               options=dict(xatol=1e-3, fatol=2e-4, maxiter=120))
xb = res.x
print(f"\nDONE {time.time()-t0:.0f}s  best=({xb[0]:.4f},{xb[1]:.4f},{xb[2]:.3f})  "
      f"RMS {1000*rms0:.1f} -> {1000*res.fun:.1f} meV", flush=True)
np.savez(f"/tmp/{tag}_fit.npz", x=xb, x0=x0, theta_list=theta_list, b1s=b1s, b2s=b2s,
         max_k=max_k, win=WIN, scales=np.array(scales))

# Dirac-cone check at best fit: min|E| at supercell Γ / K / K'
Ksc = (2 * b1s + b2s) / 3; Kp = (b1s + 2 * b2s) / 3
print("Dirac check (min|E|, meV):")
for nm, q in [("Γ", np.zeros(2)), ("K", Ksc), ("K'", Kp)]:
    d0 = dirac_matrix(m.pos, m.prefac, q)
    e = eigsh((xb[0] * Maa + xb[1] * Mab + xb[2] * d0).tocsc(), k=12, sigma=1e-5,
              which="LM", return_eigenvectors=False).real
    print(f"   {nm:2s}: {np.min(np.abs(e))*1000:.1f}")

# 3-way overlay
xm = np.linspace(0, 1, E_ml.shape[0])
_, vrec, _ = m.bands(b1s, b2s, *x0, nq=50, num_eigs=NB, sigma=4e-3)
_, vfit, _ = m.bands(b1s, b2s, *xb, nq=50, num_eigs=NB, sigma=4e-3)
xb_ = np.linspace(0, 1, vrec.shape[0])
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for a, yl, tl in [(ax[0], 0.6, "full"), (ax[1], WIN * 1.1, "fit window")]:
    a.plot(xm, E_ml, ".", ms=2.6, color="0.5")
    a.plot(xb_, vrec, "-", lw=0.6, color="tab:red", alpha=0.5)
    a.plot(xb_, vfit, "-", lw=1.0, color="tab:blue", alpha=0.85)
    a.axhline(0, ls="--", lw=0.5, c="k")
    if tl == "fit window":
        a.axhspan(-WIN, WIN, color="gold", alpha=0.07)
    for x in (1 / 3, 2 / 3):
        a.axvline(x, ls=":", lw=0.5, c="0.7")
    a.set_xticks([0, 1/3, 2/3, 1]); a.set_xticklabels(["Γ", "M", "K", "Γ"])
    a.set_ylim(-yl, yl); a.set_ylabel("E - E_F (eV)"); a.set_title(tl)
ax[0].plot([], [], ".", color="0.5", label="ML/DFT")
ax[0].plot([], [], "-", color="tab:red", label=f"recipe (.11,.11,.78) {1000*rms0:.0f}meV")
ax[0].plot([], [], "-", color="tab:blue", label=f"fit ({xb[0]:.3f},{xb[1]:.3f},{xb[2]:.2f}) {1000*res.fun:.0f}meV")
ax[0].legend(loc="upper right", fontsize=8)
fig.suptitle(f"{tag}: θ12={abs(theta_list[0]):.2f}° θ23={theta_list[2]:.2f}° (α23={0.11/(6.58*2*1.703*np.sin(np.radians(theta_list[2])/2)):.3f})  max_k={max_k}")
plt.tight_layout(); plt.savefig(f"/tmp/fit_{tag}.png", dpi=140)
print(f"wrote /tmp/fit_{tag}.png", flush=True)

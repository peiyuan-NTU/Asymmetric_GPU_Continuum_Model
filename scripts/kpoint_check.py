"""Where is the Dirac cone? Print bands nearest E=0 at the high-symmetry points
(Γ, M, K) for ML and for the continuum (fit params)."""
import sys
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix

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
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"]) if "scales" in fit.files else (1.0, 1.0, 1.0)
theta_list = true_theta_list(i, j)
print("scales =", scales, " params =", np.round(xb, 4))
m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=scales)

# high-symmetry tar_q in supercell BZ + matching ML path indices (50 pts/seg)
pts = {"Gamma": (np.zeros(2), 0), "M": (b1s / 2, 50), "K": ((2 * b1s + b2s) / 3, 100)}


def near0(e, n=8):
    return np.sort(e[np.argsort(np.abs(e))[:n]])


for name, (q, idx) in pts.items():
    eml = near0(E_ml[idx])
    d0 = dirac_matrix(m.pos, m.prefac, q)
    ec = eigsh((xb[0] * m.M_aa + xb[1] * m.M_ab + xb[2] * d0).tocsc(), k=20, sigma=1e-5,
               which="LM", return_eigenvectors=False).real
    ec = near0(ec)
    def gap(e):
        below = e[e < 0]; above = e[e > 0]
        lo = below.max() * 1000 if len(below) else float("nan")
        hi = above.min() * 1000 if len(above) else float("nan")
        return lo, hi, np.min(np.abs(e)) * 1000

    print(f"\n=== {name} ===")
    print("  ML        (meV):", np.round(eml * 1000, 1))
    print("  continuum (meV):", np.round(ec * 1000, 1))
    gl, gh, gm = gap(eml); print(f"  ML   nearest below/above 0: [{gl:.1f}, {gh:.1f}]  min|E|={gm:.1f} meV")
    gl, gh, gm = gap(ec); print(f"  cont nearest below/above 0: [{gl:.1f}, {gh:.1f}]  min|E|={gm:.1f} meV")

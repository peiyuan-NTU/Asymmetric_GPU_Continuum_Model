"""Test the angle-convention fix: use the TRUE twist angles (3.89 & 1.297 = theta(8),
theta(25)) instead of the averaged convention, and check where the Dirac cones land.
ML reference (TTG_8_25): Gamma min|E|~0.7, K min|E|~3.1 meV."""
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, dirac_matrix

tag = "TTG_8_25"
R = np.loadtxt(f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
b1s, b2s = R[0, :2], R[1, :2]
Ksc = (2*b1s+b2s)/3; Kp = (b1s+2*b2s)/3
pts = {"Gamma": np.zeros(2), "K": Ksc, "K'": Kp}

th8 = np.degrees(np.arccos((3*64+24+0.5)/(3*64+24+1)))      # 3.890
th25 = np.degrees(np.arccos((3*625+75+0.5)/(3*625+75+1)))   # 1.297

ANGLE_SETS = {
    "AVG (old/wrong) [-2.59,0,3.89]": [-2.594, 0.0, 3.890],
    "TRUE [-3.89,0,1.297]":           [-th8, 0.0, th25],
    "TRUE [-1.297,0,3.89]":           [-th25, 0.0, th8],
}
PARAMS = (0.11, 0.11, 0.78)


def cone_check(theta_list, scales):
    m = TTLGModel(theta_list, max_k=3, grid_search=24, scales=scales)
    out = {}
    for nm, q in pts.items():
        d0 = dirac_matrix(m.pos, m.prefac, q)
        e = eigsh((PARAMS[0]*m.M_aa+PARAMS[1]*m.M_ab+PARAMS[2]*d0).tocsc(), k=12,
                  sigma=1e-5, which="LM", return_eigenvectors=False).real
        out[nm] = np.min(np.abs(e))*1000
    return m.N, out


print(f"theta(8)={th8:.3f}  theta(25)={th25:.3f}   ML: Gamma~0.7  K~3.1 meV\n")
for name, tl in ANGLE_SETS.items():
    for sc in [(1.0, 1.0, 1.0), (0.996, 1.0, 1.0)]:
        N, o = cone_check(tl, sc)
        g, k, kp = o["Gamma"], o["K"], o["K'"]
        print(f"{name:32s} scale={sc}  ndof={N}")
        print(f"      min|E|:  Gamma={g:6.1f}   K={k:6.1f}   Kp={kp:6.1f}  meV")

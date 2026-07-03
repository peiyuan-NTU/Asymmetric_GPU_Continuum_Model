"""Does a 0.5% biaxial lattice scaling on an outer layer make the K Dirac cone appear?
For several scale configs, print min|E| at supercell Γ, K, K' (continuum, fit params).
K cone present  <=>  min|E| at K -> ~0.
ML reference (TTG_8_25): Γ min|E|~0.7, K min|E|~3.1 meV (cone), K' similar.
"""
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

tag, i, j, max_k = "TTG_8_25", 8, 25, 3
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
theta_list = tag_theta_list(i, j)
Ksc = (2 * b1s + b2s) / 3
Kp = (b1s + 2 * b2s) / 3
pts = {"Γ": np.zeros(2), "K": Ksc, "K'": Kp}

configs = {
    "baseline      ": (1.0, 1.0, 1.0),
    "L1 +0.5%      ": (1.005, 1.0, 1.0),
    "L1 -0.5%      ": (0.995, 1.0, 1.0),
    "L3 +0.5%      ": (1.0, 1.0, 1.005),
    "L3 -0.5%      ": (1.0, 1.0, 0.995),
}


def min0(m, q):
    d0 = dirac_matrix(m.pos, m.prefac, q)
    e = eigsh((xb[0]*m.M_aa + xb[1]*m.M_ab + xb[2]*d0).tocsc(), k=12, sigma=1e-5,
              which="LM", return_eigenvectors=False).real
    return np.min(np.abs(e)) * 1000


print(f"{tag}  (ML: Γ~0.7  K~3.1  K'~? meV)")
print(f"{'config':16s} {'minE@Γ':>8s} {'minE@K':>8s} {'minE@K’':>8s}  (meV)")
for name, sc in configs.items():
    m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=sc)
    vals = [min0(m, q) for q in pts.values()]
    print(f"{name:16s} {vals[0]:8.1f} {vals[1]:8.1f} {vals[2]:8.1f}")

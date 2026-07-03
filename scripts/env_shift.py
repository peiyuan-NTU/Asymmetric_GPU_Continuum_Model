"""The two Dirac cones sit at different energies (layer-environment on-site shift).
Add per-layer on-site potential V_l and find values that put the Gamma cone at ~-0.7
and the K cone at ~-3.1 meV (ML). Report SIGNED cone energy (eigenvalue nearest 0)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix

tag, i, j = "TTG_8_25", 8, 25
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"])
m = TTLGModel(true_theta_list(i, j), max_k=3, grid_search=24, scales=scales)
N = m.N
Ksc = (2*b1s+b2s)/3
base = xb[0]*m.M_aa + xb[1]*m.M_ab

# per-layer on-site projectors (both sublattices)
MVl = []
for L in (1, 2, 3):
    d = np.repeat((m.lay == L).astype(float), 2)
    MVl.append(coo_matrix((d, (np.arange(2*N), np.arange(2*N))), shape=(2*N, 2*N)).tocsr())


def signed_cone(q, V):   # V in meV per layer
    H = base + xb[2]*dirac_matrix(m.pos, m.prefac, q)
    for l in range(3):
        H = H + (V[l]/1000.0)*MVl[l]
    e = eigsh(H.tocsc(), k=10, sigma=1e-5, which="LM", return_eigenvectors=False).real
    return e[np.argmin(np.abs(e))]*1000


print("layer1=L0(bottom,-1.297 strained)  layer2=L1(mid,0)  layer3=L2(top,3.89)")
print("ML target: Gamma cone -0.7,  K cone -3.1 meV\n")
print(f"{'V (L0,L1,L2) meV':24s} {'Gamma':>8s} {'K':>8s}")
for V in [(0, 0, 0), (0, -6, 0), (0, 6, 0), (0, 0, -6), (0, 0, 6),
          (0, -3, -6), (0, -6, -3), (0, -4, -8), (0, 3, -6), (-6, 0, 0)]:
    g = signed_cone(np.zeros(2), V); k = signed_cone(Ksc, V)
    print(f"{str(V):24s} {g:8.1f} {k:8.1f}")

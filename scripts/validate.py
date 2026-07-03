"""Validate the Python port against the MATLAB .mat reference bands."""
import sys
import numpy as np
import scipy.io as sio
from ttlg_continuum import TTLGModel, tag_theta_list

tag = sys.argv[1] if len(sys.argv) > 1 else "TTG_2_12"
i, j = (int(x) for x in tag.replace("TTG_", "").split("_"))

ref = sio.loadmat(f"/home/peiyuan/ttlg/data/{tag}_bm_supermoire_bands.mat")
b1s = ref["b1_super"].ravel()
b2s = ref["b2_super"].ravel()
theta_ref = ref["theta_list"].ravel()
vals_ref = ref["vals"]
ndof_ref = int(ref["ndof"][0, 0])
nq = int(ref["nq"][0, 0])

theta_list = tag_theta_list(i, j)
print(f"{tag}: theta_list(py)={np.round(theta_list,4)}  theta_list(ref)={np.round(theta_ref,4)}")

m = TTLGModel(theta_list, max_k=4, grid_search=20)
print(f"ndof  py={m.N}   ref={ndof_ref}   {'OK' if m.N == ndof_ref else 'MISMATCH'}")

w_aa = w_ab = 0.11
vfc = 0.78

q_list, pt = m.kpath(b1s, b2s, nq)
print(f"nk py={len(q_list)} ref={vals_ref.shape[0]}")

for label, ik in [("Gamma", 0), ("M", nq), ("K", 2 * nq)]:
    e_py = m.eigs_at(q_list[ik], w_aa, w_ab, vfc, num_eigs=100, sigma=4e-3)
    e_ref = np.sort(vals_ref[ik])
    d = np.abs(e_py - e_ref)
    print(f"\n[{label}] k#{ik}  max|Δ|={d.max():.2e}  mean|Δ|={d.mean():.2e}")
    print("  py :", np.round(e_py[:8], 4))
    print("  ref:", np.round(e_ref[:8], 4))

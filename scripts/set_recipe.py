"""Write the canonical result npz: correct angles + L0 strain + STANDARD params
(w_aa=w_ab=0.11, vfc=0.78). No Chamfer fit (which degrades the cone positions)."""
import sys
import numpy as np
from ttlg_continuum import true_theta_list

tag = sys.argv[1]; i = int(sys.argv[2]); j = int(sys.argv[3])
s1 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.996
R = np.loadtxt("/home/peiyuan/ttg27_dft/diag_dft/rlat.dat" if tag == "ttg27"
               else f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
b1s, b2s = R[0, :2], R[1, :2]
np.savez(f"/tmp/{tag}_fit.npz",
         x=np.array([0.11, 0.11, 0.78]), x0=np.array([0.11, 0.11, 0.78]),
         theta_list=np.array(true_theta_list(i, j)), b1s=b1s, b2s=b2s,
         max_k=3, win=0.25, scales=np.array([s1, 1.0, 1.0]))
print(f"wrote /tmp/{tag}_fit.npz  theta={np.round(true_theta_list(i,j),3)} scale=({s1},1,1) params=(0.11,0.11,0.78)")

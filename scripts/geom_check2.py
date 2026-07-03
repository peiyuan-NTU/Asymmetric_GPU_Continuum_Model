"""Check: do the CORRECT twist angles (the two TBG angles from the xlsx, theta(i) &
theta(j)) make the moire vectors commensurate (integer) with the DFT supercell b_super,
unlike the averaged convention the MATLAB model used?"""
import numpy as np
from ttlg_continuum import layer_recip, K_point

tag = "TTG_8_25"
R = np.loadtxt(f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
b1, b2 = R[0, :2], R[1, :2]
B = np.array([b1, b2]).T
Binv = np.linalg.inv(B)

th8 = np.degrees(np.arccos((3*8*8+3*8+0.5)/(3*8*8+3*8+1)))      # 3.890
th25 = np.degrees(np.arccos((3*25*25+3*25+0.5)/(3*25*25+3*25+1)))  # 1.297
print(f"theta(8)={th8:.4f}  theta(25)={th25:.4f}")

K0 = K_point(layer_recip(0.0))


def qfrac(theta_list):
    th = [np.deg2rad(t) for t in theta_list]
    K = [K_point(layer_recip(t)) for t in th]
    q12 = K[0]-K[1]; q23 = K[1]-K[2]
    return Binv @ q12, Binv @ q23


for name, tl in [("AVG (MATLAB) [-2.59,0,3.89]", [-2.594, 0, 3.890]),
                 ("correct A  [-3.89,0,1.297]", [-th8, 0, th25]),
                 ("correct B  [-1.297,0,3.89]", [-th25, 0, th8]),
                 ("correct C  [-3.89,0,-1.297]", [-th8, 0, -th25]),
                 ("correct D  [3.89,0,1.297]", [th8, 0, th25])]:
    f12, f23 = qfrac(tl)
    def closeint(f):
        return np.max(np.abs(f - np.round(f)))
    print(f"{name:30s} q12_frac={np.round(f12,3)} (int err {closeint(f12):.3f})  "
          f"q23_frac={np.round(f23,3)} (int err {closeint(f23):.3f})")

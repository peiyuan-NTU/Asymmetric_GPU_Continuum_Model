"""Ground the commensurate construction in real numbers:
read the DFT supercell reciprocal lattice (rlat.dat), get the two moire vectors
q12,q23, express them in supercell fractional coords (-> commensuration integers),
and find the hexagonal primitive vectors + verify C6 of the supercell lattice."""
import numpy as np
from ttlg_continuum import layer_recip, K_point, tag_theta_list

tag, i, j = "TTG_8_25", 8, 25
R = np.loadtxt(f"/home/peiyuan/poscar_batch/{tag}/diag/rlat.dat")
b1, b2 = R[0, :2], R[1, :2]
theta_list = tag_theta_list(i, j)
thetas = [np.deg2rad(t) for t in theta_list]

print("rlat b1 =", np.round(b1, 5), " |b1| =", round(np.linalg.norm(b1), 5))
print("rlat b2 =", np.round(b2, 5), " |b2| =", round(np.linalg.norm(b2), 5))
ang = np.degrees(np.arccos(b1 @ b2 / (np.linalg.norm(b1)*np.linalg.norm(b2))))
print("angle(b1,b2) =", round(ang, 2), "deg")

K = [K_point(layer_recip(t)) for t in thetas]
q12 = K[0] - K[1]; q23 = K[1] - K[2]
print("\n|q12| =", round(np.linalg.norm(q12), 5), " |q23| =", round(np.linalg.norm(q23), 5),
      " |q23|/|q12| =", round(np.linalg.norm(q23)/np.linalg.norm(q12), 4))
print("angle(q12,q23) =", round(np.degrees(np.arccos(q12 @ q23/(np.linalg.norm(q12)*np.linalg.norm(q23)))), 2))

B = np.array([b1, b2]).T
Binv = np.linalg.inv(B)
print("\nq12 in supercell frac:", np.round(Binv @ q12, 4))
print("q23 in supercell frac:", np.round(Binv @ q23, 4))

# shortest lattice vectors of the supercell reciprocal lattice
vs = []
for m in range(-4, 5):
    for n in range(-4, 5):
        if m == 0 and n == 0:
            continue
        v = m*b1 + n*b2
        vs.append((np.linalg.norm(v), m, n, v))
vs.sort()
print("\nshortest supercell reciprocal vectors:")
for nrm, m, n, v in vs[:8]:
    print(f"  ({m:+d},{n:+d}) |v|={nrm:.5f}  v={np.round(v,5)}")

# C6 test: is the lattice closed under 60-deg rotation?
c, s = np.cos(np.pi/3), np.sin(np.pi/3)
R60 = np.array([[c, -s], [s, c]])
short = np.array([v for _, _, _, v in vs[:6]])
miss = 0
for v in short:
    vr = R60 @ v
    d = np.min(np.linalg.norm(short - vr, axis=1))
    if d > 1e-3 * np.linalg.norm(v):
        miss += 1
print(f"\nC6 closure of 6 shortest vectors: {6-miss}/6 map back  ({'C6' if miss==0 else 'not C6 in this set'})")

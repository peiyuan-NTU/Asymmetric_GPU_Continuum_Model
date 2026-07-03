"""Step 2: moire-BZ <-> monolayer-K relationship (the folding), rigorously.

Each layer l has its Dirac at K_l (monolayer K, twisted+strained). The interlayer
tunneling's Fourier components live on the moire reciprocal lattice; the first-shell
scattering vectors are q = K_a - K_b and its 120-deg rotations. We:
  (1) get the three layer K's,
  (2) build the adjacent moire-q's (L0-L1, L1-L2) and the moire reciprocal lattice,
  (3) verify that lattice == the supercell reciprocal b_super,
  (4) fold each K_l into the moire BZ -> the cone positions (L0->K, L1,L2->Gamma)."""
import numpy as np
np.set_printoptions(suppress=True, precision=4)
G = np.load(r"C:\Users\peter\AppData\Local\Temp\ttg825_correct_geom.npz")
K = [G["K0"], G["K1"], G["K2"]]; b1s, b2s = G["b1s"], G["b2s"]
Ksc = (2*b1s + b2s)/3
c,s = np.cos(2*np.pi/3), np.sin(2*np.pi/3); R120 = np.array([[c,-s],[s,c]])

q01 = K[0]-K[1]            # L0-L1 first-shell moire-q (2.594 deg)
q12 = K[1]-K[2]            # L1-L2 first-shell moire-q (3.89 deg)
print("layer Dirac K (1/A):")
for nm,k in zip(["L0","L1","L2"],K): print(f"  {nm}: ({k[0]:+.4f},{k[1]:+.4f}) |K|={np.linalg.norm(k):.4f}")
print(f"\nadjacent moire-q:  |q01(L0-L1)|={np.linalg.norm(q01):.4f}  |q12(L1-L2)|={np.linalg.norm(q12):.4f}")

# moire reciprocal primitive from each pair: G_M = q - R120 q  (= b_M, the moire reciprocal)
GM_01 = q01 - R120@q01
GM_12 = (q12 - R120@q12)
print(f"|G_M(L0-L1)| = {np.linalg.norm(GM_01):.4f} ,  |G_M(L1-L2)| = {np.linalg.norm(GM_12):.4f}")
print(f"ratio = {np.linalg.norm(GM_12)/np.linalg.norm(GM_01):.3f}  (expect 3:1 -> L1-L2 moire is 1/3 the size)")
print(f"\nsupercell reciprocal |b1s|={np.linalg.norm(b1s):.4f}; the COMMON moire lattice should equal it")
print(f"  G_M(L0-L1) vs b_super: |G_M(L0-L1)|={np.linalg.norm(GM_01):.4f}  (the finer/super lattice)")
# express b1s,b2s in terms of GM_01,GM_12 to confirm they span the same lattice
GM2 = R120@GM_01
Bsuper = np.array([b1s,b2s]).T
coords = np.linalg.solve(np.array([GM_01,GM2]).T, Bsuper)   # b_super in (GM_01,GM2) basis
print(f"  b1s,b2s in (G_M01, R120 G_M01) basis =\n{coords}  (integers -> same lattice)")

# FOLDING: each K_l, reduced into the moire BZ (mod the moire reciprocal lattice = b_super)
B = np.array([b1s,b2s]).T
def fold(v):
    co=np.linalg.solve(B,v); co-=np.round(co); return B@co
spec={"Gamma":np.zeros(2),"K":Ksc,"Kp":(b1s+2*b2s)/3,"M":b1s/2}
def classify(p):
    best,bd=None,9
    for nm,pp in spec.items():
        d=np.linalg.norm(fold(p-pp))
        if d<bd: bd,best=d,nm
    return best,bd
print("\nFOLD each layer Dirac into the moire BZ (relative to L1):")
for nm,k in zip(["L0","L1","L2"],K):
    p=fold(k-K[1]); cl,d=classify(p); print(f"  {nm}: -> {cl}  (residual {d:.5f} 1/A)")
print("\n=> moire-BZ <-> monolayer-K relationship: L1,L2 Dirac fold to Gamma; L0 Dirac folds to K.")

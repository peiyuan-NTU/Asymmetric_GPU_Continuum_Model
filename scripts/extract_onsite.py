"""Extract per-layer pz on-site energy from the ML/DFT Hamiltonian (DeepH h5).
orbital_types per C = [0,0,1,1,2] -> 13 orbitals: s,s, p(3),p(3), d(5).
On-site key format: '[0, 0, 0, i, i]' (1-indexed atom). Report per-layer mean of each
diagonal orbital + layer differences -> the environment on-site shift V_l."""
import numpy as np
import h5py

D = "/home/peiyuan/poscar_batch/TTG_8_25/diag"

# --- site z -> layer ---
sp = np.loadtxt(f"{D}/site_positions.dat")
sp = sp if sp.shape[0] == 3 else sp.T          # make (3, N): x,y,z rows
z = sp[2]
N = len(z)
# cluster z into 3 layers
zs = np.sort(z); cuts = np.argsort(np.diff(zs))[-2:]
bnds = np.sort((zs[np.sort(cuts)] + zs[np.sort(cuts)+1]) / 2)
layer = np.digitize(z, bnds)                    # 0,1,2 by increasing z
print("layer z-means:", [round(z[layer == L].mean(), 3) for L in range(3)],
      " counts:", [int((layer == L).sum()) for L in range(3)])

# --- on-site diagonals ---
f = h5py.File(f"{D}/hamiltonians_pred.h5", "r")
norb = 13
onsite = np.full((N, norb), np.nan)
miss = 0
for i in range(1, N + 1):
    k = f"[0, 0, 0, {i}, {i}]"
    if k in f:
        onsite[i - 1] = np.real(np.diag(f[k][:]))
    else:
        miss += 1
f.close()
print(f"atoms={N} onsite missing={miss}")

# orbital labels (OpenMX order l=1: try both; report all 6 p diagonals)
labels = ["s1", "s2", "p1a", "p1b", "p1c", "p2a", "p2b", "p2c", "d1", "d2", "d3", "d4", "d5"]
print(f"\n{'orb':5s} " + " ".join(f"L{L}(z{round(z[layer==L].mean(),1)})" for L in range(3)) + "   dL2-L0  dL1-L0  (eV)")
for o in range(norb):
    means = [np.nanmean(onsite[layer == L, o]) for L in range(3)]
    print(f"{labels[o]:5s} " + " ".join(f"{mu:12.4f}" for mu in means) +
          f"   {means[2]-means[0]:+.4f} {means[1]-means[0]:+.4f}")

# per-layer std of the p orbitals (moire modulation magnitude)
print("\nper-layer std (meV) of p-orbital on-site (moire modulation):")
for o in range(2, 8):
    s = [1000*np.nanstd(onsite[layer == L, o]) for L in range(3)]
    print(f"  {labels[o]}: " + " ".join(f"L{L}={s[L]:.1f}" for L in range(3)))

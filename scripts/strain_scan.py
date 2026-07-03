"""Fine scan of bottom-layer (L1) biaxial scaling; find delta that best opens the
K Dirac cone. Also measure the actual per-layer in-plane lattice constant from the
relaxed structure to get the real delta."""
import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

tag, i, j, max_k = "TTG_8_25", 8, 25, 3
fit = np.load(f"/tmp/{tag}_fit.npz"); xb = fit["x"]; b1s, b2s = fit["b1s"], fit["b2s"]
theta_list = tag_theta_list(i, j)
Ksc = (2 * b1s + b2s) / 3


def min0(m, q):
    d0 = dirac_matrix(m.pos, m.prefac, q)
    e = eigsh((xb[0]*m.M_aa + xb[1]*m.M_ab + xb[2]*d0).tocsc(), k=12, sigma=1e-5,
              which="LM", return_eigenvectors=False).real
    return np.min(np.abs(e)) * 1000


print("fine scan L1 scale:")
print(f"{'L1 scale':>10s} {'δ(%)':>7s} {'minE@Γ':>8s} {'minE@K':>8s}")
for sc1 in [1.000, 0.999, 0.998, 0.997, 0.996, 0.995, 0.994, 0.993, 0.992, 0.990]:
    m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=(sc1, 1.0, 1.0))
    print(f"{sc1:10.3f} {100*(sc1-1):7.2f} {min0(m, np.zeros(2)):8.1f} {min0(m, Ksc):8.1f}")

# --- measure real per-layer lattice constant from relaxed structure ---
print("\nmeasure per-layer NN C-C distance from openmx.xyz:")
try:
    lines = open(f"/home/peiyuan/poscar_batch/{tag}/openmx.xyz").read().split("\n")
    nat = int(lines[0].split()[0])
    xyz = []
    for ln in lines[2:2 + nat]:
        p = ln.split()
        if len(p) >= 4:
            xyz.append([float(p[1]), float(p[2]), float(p[3])])
    xyz = np.array(xyz)
    z = xyz[:, 2]
    # cluster into 3 layers by z
    order = np.argsort(z)
    zs = z[order]
    gaps = np.diff(zs)
    cuts = np.argsort(gaps)[-2:]
    bnds = np.sort(zs[cuts] + gaps[cuts] / 2)
    lab = np.digitize(z, bnds)
    for L in range(3):
        sub = xyz[lab == L]
        if len(sub) < 4:
            continue
        # mean nearest-neighbour in-plane distance
        from scipy.spatial import cKDTree
        t = cKDTree(sub[:, :2])
        d, _ = t.query(sub[:, :2], k=2)
        nn = d[:, 1]
        print(f"  layer z~{sub[:,2].mean():7.3f}  n={len(sub):5d}  <NN>={np.median(nn):.4f} Å  "
              f"(rel to 1.420: {100*(np.median(nn)/1.420-1):+.2f}%)")
except Exception as e:
    print("  (structure measure failed:", e, ")")

"""Is the spurious level splitting a C3-symmetry artifact of the kDoF basis?
Check (a) supercell geometry, (b) whether the kDoF momentum set is closed under
C3 rotation (about the moire Gamma = origin of the centered DOF frame)."""
import numpy as np
from ttlg_continuum import TTLGModel, tag_theta_list, K_point

tag, i, j = "TTG_8_25", 8, 25
fit = np.load(f"/tmp/{tag}_fit.npz"); b1s, b2s = fit["b1s"], fit["b2s"]
scales = tuple(float(x) for x in fit["scales"]) if "scales" in fit.files else (1.0, 1.0, 1.0)
theta_list = tag_theta_list(i, j)

# (a) supercell geometry
ang = np.degrees(np.arccos(np.dot(b1s, b2s) / (np.linalg.norm(b1s) * np.linalg.norm(b2s))))
print(f"supercell: |b1|={np.linalg.norm(b1s):.5f} |b2|={np.linalg.norm(b2s):.5f} angle={ang:.2f}°  "
      f"({'hexagonal' if abs(np.linalg.norm(b1s)-np.linalg.norm(b2s))<1e-3 and abs(abs(ang)-120)<1 else 'NOT hex'})")

c, s = np.cos(2*np.pi/3), np.sin(2*np.pi/3)
R3 = np.array([[c, -s], [s, c]])


def c3_closure(scales, tol=1e-3):
    m = TTLGModel(theta_list, max_k=3, grid_search=20, scales=scales)
    pos, lay = m.pos, m.lay
    # rotate about origin; check each rotated point has a partner in same layer
    miss = 0
    for L in (1, 2, 3):
        P = pos[lay == L]
        Pr = P @ R3.T
        for q in Pr:
            d = np.min(np.linalg.norm(P - q, axis=1))
            if d > tol:
                miss += 1
    return m.N, miss


for sc, nm in [((1.0, 1.0, 1.0), "unstrained"), (scales, f"strained {scales}")]:
    N, miss = c3_closure(sc)
    print(f"{nm:22s} ndof={N}  C3-rotated points without partner: {miss}/{N}  "
          f"({'C3-closed' if miss == 0 else 'C3 BROKEN'})")

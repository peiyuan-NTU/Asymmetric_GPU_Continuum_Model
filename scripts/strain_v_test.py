"""Does adding the biaxial-strain scalar deformation potential (layer on-site V on the
scaled bottom layer) tighten the fit? Scan V_bottom at fixed strained geometry + w/vfc."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, tag_theta_list, dirac_matrix

HARTREE = 27.211386245988
tag, i, j, max_k = "TTG_8_25", 8, 25, 3
SCALES = (0.996, 1.0, 1.0)
W_AA, W_AB, VFC = 0.1322, 0.0976, 0.738     # strained fit


def parse_band(path):
    L = open(path).read().split("\n")
    chem = float(L[0].split()[2]); ns = int(L[2]); ii = 3 + ns
    ks, Es = [], []
    while ii < len(L):
        if not L[ii].strip():
            ii += 1; continue
        h = L[ii].split()
        if len(h) == 4:
            ks.append([float(x) for x in h[1:]]); Es.append(np.array(L[ii+1].split(), float)); ii += 2
        else:
            ii += 1
    return np.array(ks), np.array(Es), chem


def nn(a, b):
    b = np.sort(b); idx = np.clip(np.searchsorted(b, a), 1, len(b)-1)
    return np.minimum(np.abs(a-b[idx]), np.abs(a-b[idx-1]))


ks, Es, chem = parse_band(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E_ml = (Es-chem)*HARTREE
fit = np.load(f"/tmp/{tag}_fit.npz"); b1s, b2s = fit["b1s"], fit["b2s"]
theta_list = tag_theta_list(i, j)
m = TTLGModel(theta_list, max_k=max_k, grid_search=20, scales=SCALES)

# on-site projector on bottom layer (layer 1) DOFs, both sublattices
N = m.N
diagV = np.repeat((m.lay == 1).astype(float), 2)
MV1 = coo_matrix((diagV, (np.arange(2*N), np.arange(2*N))), shape=(2*N, 2*N)).tocsr()

Ksc = (2*b1s+b2s)/3; Kp = (b1s+2*b2s)/3
sel = list(range(0, E_ml.shape[0], 10))
D0p = [dirac_matrix(m.pos, m.prefac, ks[k, :2] @ np.array([b1s, b2s])) for k in sel]
mlw = [E_ml[k][np.abs(E_ml[k]) < 0.25] for k in sel]
base = W_AA*m.M_aa + W_AB*m.M_ab


def mn(H, q):
    d0 = dirac_matrix(m.pos, m.prefac, q)
    e = eigsh((H+VFC*d0).tocsc(), k=12, sigma=1e-5, which="LM", return_eigenvectors=False).real
    return np.min(np.abs(e))*1000


def rms(Hbase):
    tot = cnt = 0
    for d0, ml in zip(D0p, mlw):
        if len(ml) == 0:
            continue
        e = eigsh((Hbase+VFC*d0).tocsc(), k=40, sigma=4e-3, which="LM", return_eigenvectors=False).real
        co = e[np.abs(e) < 0.25]
        if len(co):
            tot += np.sum(nn(ml, co)**2)+np.sum(nn(co, ml)**2); cnt += len(ml)+len(co)
    return 1000*np.sqrt(tot/cnt)


print(f"{tag} strained {SCALES}  (ML: Γ~0.7 K~3.1 meV)")
print(f"{'V_bot(meV)':>10s} {'minE@Γ':>8s} {'minE@K':>8s} {'Chamfer':>8s}")
for V in [-30, -20, -10, 0, 10, 16, 20, 30]:
    Hb = base + (V/1000.0)*MV1
    print(f"{V:10d} {mn(Hb, np.zeros(2)):8.1f} {mn(Hb, Ksc):8.1f} {rms(Hb):8.1f}")

"""
Asymmetric twisted trilayer graphene (TTG) Bistritzer-MacDonald / supermoire
continuum model -- quantitative fit to ML/DFT band structures (test case TTG_8_25).

Single valley (K). Momenta in 1/Angstrom, energies in eV.

GEOMETRY (definitive, read from the structure generator asy_ttg_poscar_gen.py):
  A TTG_i_j is built from two TBGs sharing one hexagonal supercell. Base a0 = 2.47 A.
  Layer z-order [L0,L1,L2] = [TBG_j top, TBG_i bottom, TBG_i top]. The ADJACENT twists
  are NOT theta(i),theta(j): each TBG's supercell sits at psi=theta/2, so aligning both
  to the shared cell gives
        theta_12 (L0-L1, adjacent)          = (theta(i)+theta(j))/2   [TTG_8_25 -> 2.594 deg]
        theta_23 (L1-L2, adjacent)          =  theta(i)               [         -> 3.890 deg]
        theta_13 (L0-L2, outer-outer, weak) =  theta(j)               [         -> 1.297 deg]
  Folding of the monolayer Dirac cones onto the supercell BZ (verified, residual 0):
        L0 -> supercell K ,   L1,L2 -> supercell Gamma .
  => tag_theta_list(i,j) is the CORRECT averaged convention; the earlier
     true_theta_list = [-theta(j),0,theta(i)] is WRONG (see those two functions).

RECOMMENDED USE: basis="super"  (TTLGModel(..., basis="super", super_b=(b1s,b2s))).
  Builds the basis on the MEASURED supercell reciprocal lattice and places each cone at
  its folded position -- independent of the noisy per-layer Dirac-K extraction, which was
  the source of every early failure. H_strain(...) then adds the per-layer strain terms
  (pseudo-gauge / velocity / scalar) and the intrinsic per-layer on-site V_onsite.

Hamiltonian is linear in the fit parameters (fast re-evaluation for fitting):
    H(k) = w_aa*M_aa + w_ab*M_ab + vfc*D0(k)     (rigid structure => w_aa = w_ab = w)
M_aa, M_ab (interlayer, k-independent) and the per-DOF Dirac prefactors are precomputed once.

BEST FIT (TTG_8_25, rigid, a012 64-core Chamfer): per-layer Fermi velocity
    vfc_outer(L0=L2)=0.866, vfc_mid(L1)=0.518, w=0.123 eV,
    V_onsite=[-3.6,-76.5,-0.6] meV (middle layer deep)  ->  RMS 9.26 meV.

Original MATLAB source: /home/peiyuan/ttlg (Layer.m, getRecip.m, kDoF_tri.m,
gen_interlayer_terms.m, gen_intralayer_terms_dirac.m, ttlg_run_supermoire.m).
"""
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.linalg import eigsh

HBAR_VF = 6.582   # eV*Angstrom at vfc = 1   (matches MATLAB: vf = 6.582*vfc)
ACC = 1.42        # C-C distance, Angstrom
ALPHA = 1.42 * np.sqrt(3)   # graphene lattice constant


# ---------------------------------------------------------------- geometry
def get_recip(A):
    """A: 2x2 real, columns = a1, a2. Returns G: columns = g1, g2 (= 2pi inv(A)^T)."""
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    a1, a2 = A[:, 0], A[:, 1]
    G = np.zeros((2, 2))
    G[:, 0] = 2 * np.pi * (R @ a2) / (a1 @ (R @ a2))
    G[:, 1] = 2 * np.pi * (R @ a1) / (a2 @ (R @ a1))
    return G


def layer_recip(theta_rad, scale=1.0):
    """scale = isotropic (biaxial) lattice-constant factor for this layer
    (e.g. 1.005 = +0.5% lattice constant -> reciprocal lattice shrinks by ~0.5%)."""
    A_local = ALPHA * scale * np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    R = np.array([[c, -s], [s, c]])
    return get_recip(R @ A_local)


def K_point(G):
    return (2 * G[:, 0] + G[:, 1]) / 3.0


def theta_of(n):
    """Commensurate twist angle (deg) for integer index n."""
    x = (3 * n**2 + 3 * n + 0.5) / (3 * n**2 + 3 * n + 1)
    return np.degrees(np.arccos(x))


def tag_theta_list(i, j):
    """CORRECT adjacent-twist geometry (verified from the generator code, see module header):
    theta_12 = (theta(i)+theta(j))/2 (L0-L1), theta_23 = theta(i) (L1-L2).
    Returns [-theta_12, 0, theta_23]. Historically called the 'averaged MATLAB convention';
    it is the right one -- each TBG supercell sits at psi=theta/2, adding (theta_i-theta_j)/2
    to the adjacent L0-L1 twist."""
    ti, tj = theta_of(i), theta_of(j)
    L23 = ti
    L12 = (ti + tj) / 2.0
    return [-L12, 0.0, L23]


def true_theta_list(i, j):
    """SUPERSEDED / WRONG (kept only for reference and old-.mat validation).
    [-theta(j),0,theta(i)] mistakes the weak OUTER-OUTER pair (theta(j), next-nearest,
    L0-L2) for the L0-L1 adjacent twist. The adjacent twists are actually (theta_i+theta_j)/2
    and theta_i -- use tag_theta_list. This layout does NOT fold the cones correctly."""
    return [-theta_of(j), 0.0, theta_of(i)]


def commensurate_real_K(K0_raw, K1_raw, K2_raw):
    """Repair DFT-extracted per-layer Dirac K's for an asymmetric 3:1 TTG supermoire.

    Two corrections, both essential for the moire basis to be built correctly:
      (1) Same-corner alignment. The per-layer K extracted from atomic positions can
          land on BZ corners up to ~60 deg apart (the 6 equivalent corners). If left
          raw, |K_l - K_l'| ~ |K| (graphene scale) instead of the moire scale, so
          gen_kdof_glattice builds g1 ~ 0.9/A (graphene) instead of ~0.07/A (moire)
          and the whole moire physics is lost. We rotate K0,K2 to the same corner as K1.
      (2) Commensurate outer-layer Dirac. The strained outer layer (L0) has the noisiest
          extraction; its raw K0 gives a non-commensurate |K0-K1| that does NOT fall on
          the supermoire g-lattice, so the L0-L1 interlayer coupling silently drops out
          (L0 decouples -> no near-magic flattening at supercell K). For the exact 3:1
          commensuration q01 = q12/3 (parallel moire q's), which gives
              K0 = K1 - (K1 - K2)/3 = (4 K1 - K2)/3 .
          With this, all three L0-L1 coupling directions land exactly on the g-lattice
          (s=0 -> lattice, s=1 -> +g1, s=2 -> +g1+g2) and both TBGs couple properly.

    K1 (middle, untwisted reference) and K2 (the 3x-expanded outer layer, well extracted)
    are used as given (after corner-alignment); K0 (1x outer layer) is derived.
    Returns [K0, K1, K2]. Assumes TTG_i_j with i:j = 3:1 (e.g. TTG_8_25)."""
    def _R(deg):
        t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s], [s, c]])
    def _same_corner(Kl, Kref):
        cand = [_R(60 * k) @ np.asarray(Kl, float) for k in range(6)]
        return cand[int(np.argmin([np.linalg.norm(c - Kref) for c in cand]))]
    K1 = np.asarray(K1_raw, float)
    K2 = _same_corner(K2_raw, K1)
    K0 = (4.0 * K1 - K2) / 3.0
    return [K0, K1, K2]


# ---------------------------------------------------------------- k-DOF
def gen_kdof_glattice(Gs, n_shells=12, Koverride=None):
    """Commensurate basis on the supermoire (1.297-deg L0-L1 moire) reciprocal lattice.
    g1,g2 = moire reciprocal primitives from q_a = K_L0-K_L1; same g-lattice for all
    layers (shifted to each layer's Dirac). The L0-L1 coupling lands on 1*g, the L1-L2
    coupling on 3*g vectors -> exact commensurate folding, C6-symmetric cutoff."""
    K = Koverride if Koverride is not None else [K_point(Gs[t]) for t in range(3)]
    # Build the supermoire lattice from the EXACT pair L1-L2 (q_b); the L0-L1 pair is
    # only approximately commensurate (strain), so building from it tilts the lattice.
    # supermoire primitive g = b_M(3.89-deg)/3 = (q_b - R120 q_b)/3.
    qb = K[1] - K[2]
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    R = np.array([[c, s], [-s, c]])           # matches interlayer rot120 = R(-120)
    g1 = (qb - R @ qb) / 3.0
    g2 = R @ g1
    rcut = (n_shells + 0.5) * np.linalg.norm(g1)
    pos, lay = [], []
    for l in (1, 2, 3):
        shift = K[l - 1] - K[1]
        for mi in range(-n_shells, n_shells + 1):
            for ni in range(-n_shells, n_shells + 1):
                G = mi * g1 + ni * g2
                if np.linalg.norm(G) <= rcut:
                    pos.append(G + shift)
                    lay.append(l)
    return np.array(pos), np.array(lay)


def gen_kdof_msl(K, n_shells=10, tol=1e-4):
    """Momentum-space-lattice basis, robust to (in)commensuration -> lets the per-layer
    strain be an EXPLICIT, tunable parameter (set it to 0 to recover the real unstrained
    system, which DFT cannot reach because it is incommensurate).

    Built by BFS in momentum space over the interlayer scattering vectors (the SAME q-rule
    as build_interlayer: a layer-l1 state at `pos` couples to a layer-l2 state at `pos - q_s`,
    q_s = R120^s (K_l1 - K_l2)). The basis is therefore closed under the coupling for ANY K's:
    at the commensurate strain it collapses onto the clean supermoire lattice (== gen_kdof_glattice
    / basis='super'); off commensuration it fills in as the quasiperiodic approximant.
    K = per-layer Dirac momenta (from layer_recip(theta,scale) -> strain enters via `scale`)."""
    K = [np.asarray(k, float) for k in K]
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    R120 = np.array([[c, -s], [s, c]])
    pairs = [(1, 2), (2, 3)]
    qmap = {}
    for (l1, l2) in pairs:
        q1 = K[l1 - 1] - K[l2 - 1]
        qmap[(l1, l2)] = [q1, R120 @ q1, R120 @ (R120 @ q1)]
    gscale = min(np.linalg.norm(K[0] - K[1]), np.linalg.norm(K[1] - K[2]))  # finest moire q
    rcut = (n_shells + 0.5) * gscale * np.sqrt(3.0)
    shifts = {1: K[0] - K[1], 2: np.zeros(2), 3: K[2] - K[1]}     # each layer's Dirac (G=0)
    from collections import deque
    seen = {}
    dq = deque()
    def key(l, p):
        return (l, int(round(p[0] / tol)), int(round(p[1] / tol)))
    for l in (1, 2, 3):
        p = shifts[l]; k_ = key(l, p)
        if k_ not in seen:
            seen[k_] = (l, p); dq.append((l, p))
    while dq:
        l, p = dq.popleft()
        nbrs = []
        for (l1, l2), qs in qmap.items():
            if l == l1:
                for q in qs: nbrs.append((l2, p - q))
            if l == l2:
                for q in qs: nbrs.append((l1, p + q))
        for (l2, p2) in nbrs:
            if np.linalg.norm(p2) > rcut:
                continue
            k2 = key(l2, p2)
            if k2 not in seen:
                seen[k2] = (l2, p2); dq.append((l2, p2))
    items = list(seen.values())
    pos = np.array([p for (_, p) in items])
    lay = np.array([l for (l, _) in items])
    return pos, lay


def gen_kdof(Gs, max_k=4, grid_search=20, tol=1e-4):
    """Port of kDoF_tri.gen_dof. Returns pos (N,2) momenta and layer (N,) in {1,2,3}."""
    K = [K_point(Gs[t]) for t in range(3)]
    kcut1 = max_k * np.linalg.norm(K[1]) * np.sqrt(3)
    kcut2 = kcut1

    ns = np.arange(-grid_search, grid_search + 1)
    grid = np.array([(a, b) for a in ns for b in ns])   # (M,2)

    pos_all, lay_all = [], []
    for l in (1, 2, 3):
        l1, l2, l3 = l, (l % 3) + 1, ((l + 1) % 3) + 1
        b1, b2, b3 = Gs[l1 - 1], Gs[l2 - 1], Gs[l3 - 1]
        shift = K[l1 - 1] - K[1]

        k2_all = grid @ b2.T                         # (M,2)
        m2 = np.linalg.norm(k2_all, axis=1) < kcut2
        N2, K2 = grid[m2], k2_all[m2]
        k3_all = grid @ b3.T
        m3 = np.linalg.norm(k3_all, axis=1) < kcut2
        N3, K3 = grid[m3], k3_all[m3]

        for a in range(len(N2)):
            d = K2[a] - K3                            # (len(N3),2)
            ok = np.linalg.norm(d, axis=1) < kcut1
            if not ok.any():
                continue
            n2 = N2[a]
            for b in np.nonzero(ok)[0]:
                n3 = N3[b]
                k1 = b1 @ (n2 + n3)
                k_here = K2[a] + K3[b] - k1 + shift
                pos_all.append(k_here)
                lay_all.append(l1)

    pos_all = np.array(pos_all)
    lay_all = np.array(lay_all)

    # dedup by (kx,ky,layer); eigenvalues are invariant to which copy is kept
    key = np.round(np.column_stack([pos_all, lay_all]) / tol).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    keep.sort()
    return pos_all[keep], lay_all[keep]


# ---------------------------------------------------------------- Hamiltonian
def build_interlayer(pos, lay, Gs, thetas, w13=0.0, Koverride=None):
    """Return (M_aa, M_ab) sparse Hermitian structural matrices (dim 2N)."""
    N = len(pos)
    # each layer's actual K (includes per-layer lattice scaling / heterostrain).
    # equals R(theta_t) @ K0 when all layers share the same lattice constant.
    K = Koverride if Koverride is not None else [K_point(Gs[t]) for t in range(3)]
    rot120 = np.array([[np.cos(2 * np.pi / 3),  np.sin(2 * np.pi / 3)],
                       [-np.sin(2 * np.pi / 3), np.cos(2 * np.pi / 3)]])
    ph = [0.0, -2 * np.pi / 3, 2 * np.pi / 3]
    P = [np.array([[0, np.exp(1j * p)], [np.exp(-1j * p), 0]]) for p in ph]
    Ieye = np.eye(2)

    tol = 1e-4
    rows_aa, cols_aa, dat_aa = [], [], []
    rows_ab, cols_ab, dat_ab = [], [], []

    pairs = [(1, 2), (2, 3)]
    if w13 > 0:
        pairs.append((1, 3))

    for (l1, l2) in pairs:
        q1 = K[l1 - 1] - K[l2 - 1]
        q2 = rot120 @ q1
        q3 = rot120 @ q2
        qs = [q1, q2, q3]

        from_idx = np.nonzero(lay == l1)[0]
        to_idx = np.nonzero(lay == l2)[0]
        # hash to-layer positions
        to_hash = {}
        for j in to_idx:
            kk = (round(pos[j, 0] / tol), round(pos[j, 1] / tol))
            to_hash[kk] = j

        for i in from_idx:
            k1 = pos[i]
            for s in range(3):
                tgt = k1 - qs[s]      # need k2 with k1 - k2 = qs
                kk = (round(tgt[0] / tol), round(tgt[1] / tol))
                j = to_hash.get(kk)
                if j is None:
                    continue
                ai, aj = 2 * i, 2 * j
                for r in range(2):
                    for c in range(2):
                        if Ieye[r, c] != 0:
                            rows_aa.append(ai + r); cols_aa.append(aj + c); dat_aa.append(Ieye[r, c])
                        if P[s][r, c] != 0:
                            rows_ab.append(ai + r); cols_ab.append(aj + c); dat_ab.append(P[s][r, c])

    M_aa = coo_matrix((dat_aa, (rows_aa, cols_aa)), shape=(2 * N, 2 * N), dtype=complex).tocsr()
    M_ab = coo_matrix((dat_ab, (rows_ab, cols_ab)), shape=(2 * N, 2 * N), dtype=complex).tocsr()
    M_aa = M_aa + M_aa.getH()
    M_ab = M_ab + M_ab.getH()
    return M_aa, M_ab


def gen_kdof_super(b1s, b2s, n_shells=12, fold=None):
    """EXPLICIT supermoire basis on the DFT supercell reciprocal lattice (b1s, b2s).

    This is the correct construction for the asymmetric supermoire: the basis lives on
    the *measured* supercell reciprocal lattice (the only trustworthy, moire-scale input),
    and each layer's Dirac cone is placed at its FOLDED supercell-BZ position via `fold`
    (the cone of layer l appears at tar_q = -fold[l]). Default = 3:1 TTG_8_25 folding:
    L0 -> supercell K (fold=-Ksc, cone at +K), L1,L2 -> supercell Gamma (fold=0).
    Crucially this is INDEPENDENT of the per-layer Dirac-momentum extraction (too noisy);
    the cone positions are exact by construction, and the interlayer coupling vectors
    (lattice vectors / Ksc, see build_interlayer_super) are likewise exact. Layers -> {1,2,3}."""
    b1s = np.asarray(b1s, float); b2s = np.asarray(b2s, float)
    Ksc = (2 * b1s + b2s) / 3.0
    if fold is None:
        fold = [-Ksc, np.zeros(2), np.zeros(2)]      # L0 -> K, L1 -> G, L2 -> G
    rcut = (n_shells + 0.5) * np.linalg.norm(b1s)
    pos, lay = [], []
    for l in range(3):
        for m in range(-n_shells, n_shells + 1):
            for n in range(-n_shells, n_shells + 1):
                G = m * b1s + n * b2s
                if np.linalg.norm(G) <= rcut:
                    pos.append(G + fold[l]); lay.append(l + 1)
    return np.array(pos), np.array(lay)


def build_interlayer_super(b1s, b2s, pos, lay):
    """Interlayer coupling for the EXPLICIT supermoire (gen_kdof_super basis).

    The coupling q-vectors are decoupled from the folded cone positions and are exact
    lattice / high-symmetry vectors of the DFT supercell:
      L1-L2 (3.89-deg, folds 3x->Gamma): q = (2 b1s + b2s) [= 3*Ksc, a lattice vector] + 120-deg rot
      L0-L1 (1.297-deg, ->supercell K):  q = -Ksc + 120-deg rot
    Both triples land every coupling exactly on the supercell lattice (verified:
    Ksc - R120 Ksc = b1s, Ksc - R240 Ksc = b1s + b2s). Returns (M_aa, M_ab) dim 2N."""
    b1s = np.asarray(b1s, float); b2s = np.asarray(b2s, float)
    N = len(pos)
    Ksc = (2 * b1s + b2s) / 3.0
    G12 = 2 * b1s + b2s
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    R120 = np.array([[c, -s], [s, c]])
    q_pairs = {(2, 3): [G12, R120 @ G12, R120 @ R120 @ G12],
               (1, 2): [-Ksc, R120 @ (-Ksc), R120 @ R120 @ (-Ksc)]}
    ph = [0.0, -2 * np.pi / 3, 2 * np.pi / 3]
    Pab = [np.array([[0, np.exp(1j * p)], [np.exp(-1j * p), 0]]) for p in ph]
    I2 = np.eye(2)
    tol = 1e-4
    raa, caa, daa, rab, cab, dab = [], [], [], [], [], []
    for (l1, l2), qs in q_pairs.items():
        fr = np.nonzero(lay == l1)[0]; to = np.nonzero(lay == l2)[0]
        hsh = {(round(pos[j, 0] / tol), round(pos[j, 1] / tol)): j for j in to}
        for i in fr:
            for si, q in enumerate(qs):
                t = pos[i] - q
                j = hsh.get((round(t[0] / tol), round(t[1] / tol)))
                if j is None:
                    continue
                ai, aj = 2 * i, 2 * j
                for r in range(2):
                    for cc in range(2):
                        if I2[r, cc]:
                            raa.append(ai + r); caa.append(aj + cc); daa.append(I2[r, cc])
                        if Pab[si][r, cc] != 0:
                            rab.append(ai + r); cab.append(aj + cc); dab.append(Pab[si][r, cc])
    M_aa = coo_matrix((daa, (raa, caa)), shape=(2 * N, 2 * N), dtype=complex).tocsr()
    M_ab = coo_matrix((dab, (rab, cab)), shape=(2 * N, 2 * N), dtype=complex).tocsr()
    return M_aa + M_aa.getH(), M_ab + M_ab.getH()


def dirac_prefactors(pos, lay, thetas):
    """Per-DOF: theta phase and base momentum. hAB0(q) = -HBAR_VF*((kx)+i ky)*e^{-i th}."""
    prefac = np.exp(-1j * np.array([thetas[l - 1] for l in lay]))   # (N,)
    return prefac


def dirac_matrix(pos, prefac, tar_q):
    """vfc-independent Dirac part D0(tar_q): block off-diagonal, dim 2N."""
    N = len(pos)
    kx = pos[:, 0] + tar_q[0]
    ky = pos[:, 1] + tar_q[1]
    hAB = -HBAR_VF * (kx + 1j * ky) * prefac     # (N,)
    rows = np.empty(2 * N, dtype=np.int64)
    cols = np.empty(2 * N, dtype=np.int64)
    dat = np.empty(2 * N, dtype=complex)
    idx = np.arange(N)
    rows[0::2] = 2 * idx;     cols[0::2] = 2 * idx + 1; dat[0::2] = hAB
    rows[1::2] = 2 * idx + 1; cols[1::2] = 2 * idx;     dat[1::2] = np.conj(hAB)
    return coo_matrix((dat, (rows, cols)), shape=(2 * N, 2 * N), dtype=complex).tocsr()


# ---------------------------------------------------------------- model wrapper
class TTLGModel:
    def __init__(self, theta_list_deg, max_k=4, grid_search=20, w13=0.0, scales=(1.0, 1.0, 1.0),
                 basis="carr", n_shells=12, align_b=None, snap_L0_K=None, K_real=None, super_b=None,
                 strain_eps=None, beta=3.14):
        self.thetas = [np.deg2rad(t) for t in theta_list_deg]
        if basis == "super":
            # EXPLICIT supermoire on the measured DFT supercell reciprocal lattice.
            # Folded cone positions (L1,L2->Gamma, L0->K) + exact lattice-vector coupling,
            # both independent of the noisy per-layer K extraction. See gen_kdof_super.
            if super_b is None:
                raise ValueError("basis='super' requires super_b=(b1s, b2s)")
            self.b1s, self.b2s = np.asarray(super_b[0], float), np.asarray(super_b[1], float)
            self.pos, self.lay = gen_kdof_super(self.b1s, self.b2s, n_shells)
            self.N = len(self.pos)
            Ksc = (2 * self.b1s + self.b2s) / 3.0
            self.K = [-Ksc, np.zeros(2), np.zeros(2)]      # folded Dirac positions (cone at -fold)
            self.M_aa, self.M_ab = build_interlayer_super(self.b1s, self.b2s, self.pos, self.lay)
            self.prefac = dirac_prefactors(self.pos, self.lay, self.thetas)
            # --- strain-aware extension (Bi-Yuan-Fu PRB 100, 035448; Koshino-Nam) ---
            # strain_eps = [eps_L0, eps_L1, eps_L2], each a 2x2 lab-frame symmetric strain
            # tensor (extracted from the relaxed structure). Cone POSITIONS already come from
            # the measured b_super (the isotropic-strain/twist part); the strain terms add what
            # b_super lacks: scalar deformation potential (cone ENERGY), pseudo-gauge field
            # (anisotropic-strain Dirac-point shift), and the anisotropic velocity tensor.
            self.eps = [np.asarray(e, float) for e in strain_eps] if strain_eps is not None \
                       else [np.zeros((2, 2))] * 3
            self.beta_strain = beta
            # per-layer pseudo-gauge field A = (sqrt3/2a) beta (eps_xx-eps_yy, -2 eps_xy), valley K
            self.A_gauge = [(np.sqrt(3) / (2 * ALPHA)) * beta *
                            np.array([e[0, 0] - e[1, 1], -2 * e[0, 1]]) for e in self.eps]
            self.eps_trace = np.array([np.trace(e) for e in self.eps])   # for scalar potential
            return
        self.Gs = [layer_recip(t, sc) for t, sc in zip(self.thetas, scales)]
        if align_b is not None:
            # global rotation so the L1-L2 moire vector aligns to (b1_super - b2_super);
            # this registers the idealized lattice to the DFT supercell so the layer Dirac
            # cones fold onto the correct high-symmetry points (L0->K, L1,L2->Gamma).
            b1a, b2a = np.asarray(align_b[0], float), np.asarray(align_b[1], float)
            Kp = [K_point(G) for G in self.Gs]
            qLL = Kp[1] - Kp[2]
            tgt = b1a - b2a
            ang = np.arctan2(tgt[1], tgt[0]) - np.arctan2(qLL[1], qLL[0])
            c, s = np.cos(ang), np.sin(ang)
            Ra = np.array([[c, -s], [s, c]])
            self.Gs = [Ra @ G for G in self.Gs]
            self.align_angle = np.degrees(ang)
        # per-layer Dirac K. If K_real (measured from the DFT structure) is given, use it
        # directly (no formula angles / alignment / snap needed): theta_l for the Dirac
        # phase is the relative orientation angle(K_l)-angle(K_L1), folded to (-30,30) deg.
        if K_real is not None:
            self.K = [np.asarray(k, float) for k in K_real]
            phi1 = np.arctan2(self.K[1][1], self.K[1][0])
            self.thetas = [(((np.arctan2(k[1], k[0]) - phi1) + np.pi / 6) % (np.pi / 3)) - np.pi / 6
                           for k in self.K]
        else:
            self.K = [K_point(G) for G in self.Gs]
            if snap_L0_K is not None:
                self.K[0] = self.K[1] - np.asarray(snap_L0_K, float)
        if basis == "g":
            self.pos, self.lay = gen_kdof_glattice(self.Gs, n_shells, Koverride=self.K)
        elif basis == "msl":
            # momentum-space-lattice basis: robust to (in)commensuration, so per-layer
            # strain (via `scales`) is an explicit tunable knob -> set scales=(1,1,1) to get
            # the real UNSTRAINED system (incommensurate; approximant spectrum).
            self.pos, self.lay = gen_kdof_msl(self.K, n_shells)
        else:
            self.pos, self.lay = gen_kdof(self.Gs, max_k, grid_search)
        self.N = len(self.pos)
        self.M_aa, self.M_ab = build_interlayer(self.pos, self.lay, self.Gs, self.thetas, w13,
                                                Koverride=self.K)
        self.prefac = dirac_prefactors(self.pos, self.lay, self.thetas)

    def H(self, tar_q, w_aa, w_ab, vfc):
        D0 = dirac_matrix(self.pos, self.prefac, tar_q)
        return (w_aa * self.M_aa + w_ab * self.M_ab + vfc * D0).tocsc()

    def H_strain(self, tar_q, w_aa, w_ab, vfc, g_scalar=0.0, strain_scale=1.0,
                 gauge=True, vel=True, V_onsite=None):
        """Strain-aware Hamiltonian (basis='super' with strain_eps set).
        Adds to the BM baseline: per-layer pseudo-gauge field A_l (shifts the Dirac point,
        from anisotropic strain), anisotropic velocity tensor (I+eps_l), scalar
        deformation potential V_S,l = g_scalar * tr(eps_l) (rigid per-layer energy shift),
        and an INTRINSIC per-layer on-site V_onsite=[V_L0,V_L1,V_L2] (eV) — the chemical
        environment shift (middle vs outer layer), independent of strain.
        `strain_scale` dials the whole strain (1 = as-extracted; 0 = unstrained limit of
        these terms). Note: cone positions still come from b_super; to truly remove the
        0.4% you must also rebuild on the unstrained moire lattice (incommensurate)."""
        N = self.N
        k = self.pos + np.asarray(tar_q, float)
        hAB = np.zeros(N, dtype=complex)
        for l in (1, 2, 3):
            msk = self.lay == l
            kk = k[msk].copy()
            if gauge:
                kk = kk + strain_scale * self.A_gauge[l - 1]
            if vel:
                kk = kk @ (np.eye(2) + strain_scale * self.eps[l - 1]).T
            hAB[msk] = -HBAR_VF * (kk[:, 0] + 1j * kk[:, 1]) * self.prefac[msk]
        rows = np.empty(2 * N, np.int64); cols = np.empty(2 * N, np.int64)
        dat = np.empty(2 * N, complex); idx = np.arange(N)
        rows[0::2] = 2 * idx; cols[0::2] = 2 * idx + 1; dat[0::2] = hAB
        rows[1::2] = 2 * idx + 1; cols[1::2] = 2 * idx; dat[1::2] = np.conj(hAB)
        D = coo_matrix((dat, (rows, cols)), shape=(2 * N, 2 * N), dtype=complex).tocsr()
        Hm = w_aa * self.M_aa + w_ab * self.M_ab + vfc * D
        diag = np.zeros(N)
        if g_scalar != 0.0:
            diag = diag + g_scalar * strain_scale * self.eps_trace[self.lay - 1]
        if V_onsite is not None:
            diag = diag + np.asarray(V_onsite, float)[self.lay - 1]   # intrinsic per-layer on-site
        if np.any(diag):
            dv = np.repeat(diag, 2)
            Hm = Hm + coo_matrix((dv, (np.arange(2 * N), np.arange(2 * N))),
                                 shape=(2 * N, 2 * N)).tocsr()
        return Hm.tocsc()

    def eigs_at(self, tar_q, w_aa, w_ab, vfc, num_eigs=100, sigma=4e-3):
        H = self.H(tar_q, w_aa, w_ab, vfc)
        e = eigsh(H, k=num_eigs, sigma=sigma, which="LM", return_eigenvectors=False)
        return np.sort(e.real)

    def kpath(self, b1_super, b2_super, nq=50):
        b1, b2 = np.asarray(b1_super, float), np.asarray(b2_super, float)
        pt = np.array([[0, 0], b1 / 2, (2 * b1 + b2) / 3, [0, 0]])
        samp = np.linspace(0, 1, nq + 1)[:-1][:, None]
        q = []
        for seg in range(3):
            q.append(pt[seg] * (1 - samp) + pt[seg + 1] * samp)
        q = np.vstack(q + [pt[-1][None, :]])
        return q, pt

    def bands(self, b1_super, b2_super, w_aa, w_ab, vfc, nq=50, num_eigs=100, sigma=4e-3, verbose=False):
        q_list, pt = self.kpath(b1_super, b2_super, nq)
        vals = np.zeros((len(q_list), num_eigs))
        for ik, q in enumerate(q_list):
            vals[ik] = self.eigs_at(q, w_aa, w_ab, vfc, num_eigs, sigma)
            if verbose and ik % 20 == 0:
                print(f"  k {ik}/{len(q_list)}", flush=True)
        return q_list, vals, pt

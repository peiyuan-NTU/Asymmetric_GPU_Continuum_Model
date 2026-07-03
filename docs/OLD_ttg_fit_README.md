# TTG continuum-model fitting (asymmetric twisted trilayer graphene)

Fit a Bistritzer–MacDonald (BM) **continuum model** to large-scale **ML/DFT band
structures** of *asymmetric* twisted trilayer graphene (θ₁₂ ≠ θ₂₃).

The ML/DFT bands were produced on `rack` (GPU-Lanczos diagonalization of an
ML-predicted DFT tight-binding Hamiltonian, OpenMX `.Band` format). This package
ports the existing MATLAB BM supermoiré model (`/home/peiyuan/ttlg`) to Python and
adds a least-squares fitter that optimizes the continuum parameters to the ML bands.

## Physics / model

* Single valley (K). Layer orientations `theta_list = [-θ₁₂, 0, θ₂₃]` (degrees).
* Dirac cone per layer with rotation phase `e^{-iθ}`, `ħv_F = 6.582·vfc` eV·Å.
* Interlayer tunneling `T = w_aa·I + w_ab·σ_φ` on the three moiré q-vectors
  for the L1–L2 (θ₁₂) and L2–L3 (θ₂₃) couplings → two distinct moirés (supermoiré).
* Momentum-space basis built by `kDoF` (Carr-style reachable-momentum lattice,
  cutoff `max_k`). At `max_k=4`, `ndof=5553` (dim 11106) for these angles.

The Hamiltonian is **linear in the fit parameters**:

```
H(k) = w_aa · M_aa + w_ab · M_ab + vfc · D0(k)
```

`M_aa`, `M_ab` (interlayer) and the per-DOF Dirac factors are geometry-only and
built once; only the assembly + diagonalization repeats during fitting.

## Geometry / angle convention

`TTG_i_j` uses the commensurate-angle formula and an asymmetric layout:

```
θ(n) = arccos[(3n² + 3n + 0.5) / (3n² + 3n + 1)]
θ₂₃ = θ(i)          θ₁₂ = (θ(i) + θ(j)) / 2
```

The supermoiré reciprocal lattice `b1_super, b2_super` (Å⁻¹) is read from the DFT
supercell `rlat.dat` (= 2π·inv(lattice)ᵀ). The band path is Γ–M–K–Γ in that
supercell BZ — identical to the ML `.Band` path, so they overlay directly.

## Files

| file | purpose |
|------|---------|
| `ttlg_continuum.py` | the model: `Layer`/`getRecip`/`kDoF`/interlayer/Dirac, `TTLGModel` class |
| `validate.py`       | check the port reproduces the MATLAB `*_bm_supermoire_bands.mat` |
| `conv.py`           | basis (`max_k`) convergence of low-energy bands |
| `compare_bands.py`  | quick ML vs reference `.mat` overlay |
| `overlay.py`        | ML vs continuum overlay at given params (`tag max_k w_aa w_ab vfc`) |
| `fit_ttg.py`        | least-squares fit of (w_aa, w_ab, vfc) to ML bands for one config |
| `compare3.py`       | ML vs recipe vs best-fit 3-way overlay (reads `<tag>_fit.npz`) |
| `batch_fit.py`      | fit all configs → `batch_fit_results.csv` + params-vs-angle figure |

## Data locations (rack)

* ML bands:  `/home/peiyuan/gpu_eig/scale_results_correctK/<tag>/openmx.Band`
  (50 bands × 150 k-pts, energies in Hartree, E_F in header line 1)
* geometry:  `/home/peiyuan/poscar_batch/<tag>/diag/rlat.dat` (ttg27 → `ttg27_dft/diag_dft/`)
* MATLAB BM model + reference bands: `/home/peiyuan/ttlg/` , `…/ttlg/data/<tag>_bm_supermoire_bands.mat`

## Usage (on rack, conda env `gpu_eig`)

```bash
source /home/peiyuan/.anaconda3/etc/profile.d/conda.sh && conda activate gpu_eig
python3 validate.py  TTG_2_12             # port check vs .mat (ndof, eigenvalues)
python3 angle_table.py                    # twist-angle ladder + BM coupling alpha
python3 fit_small.py TTG_8_25 8 25 3 0.25 # robust fit (Chamfer+Nelder-Mead) + 3-way figure
python3 breakdown.py                       # BM error vs angle across all configs
```

`fit_small.py` is the recommended fitter (scalar symmetric-Chamfer objective +
Nelder-Mead, geometry from `rlat.dat`). `fit_ttg.py`/`compare3.py`/`batch_fit.py`
are earlier least-squares variants kept for reference.

## Key result: BM is only valid when BOTH twist angles are small

BM is a small-angle theory (moiré period ≫ lattice constant). For these commensurate
asymmetric TTG, `θ23 = θ(i)` is large for the computed `i` (e.g. i=2 → 13.17°), so
**most of the dataset is outside BM validity**. The Chamfer band error (recipe
params `w_aa=w_ab=0.11`, `vfc=0.78`, window ±0.25 eV) rises monotonically with twist
angle and saturates near ~100 meV — see `breakdown.png`:

| regime            | θ23      | band error | verdict                        |
|-------------------|----------|------------|--------------------------------|
| TTG_8_25          | 3.9°     | 13 meV     | BM works                       |
| TTG_7_22          | 4.4°     | 16 meV     | BM works                       |
| TTG_6_19 / 5_*    | 5–6°     | 22–28 meV  | degrading                      |
| TTG_4_* / 3_*     | 7–9°     | 38–120 meV | BM failing                     |
| TTG_2_* (θ23=13°) | 13.2°    | 85–125 meV | BM not applicable              |

**Fit only where it is meaningful** (both angles ≲ 5°). There the recipe is already
near-optimal and the fitted parameters stay physical:

| config   | θ₁₂  | θ₂₃  | w_aa  | w_ab  | vfc   | RMS (recipe → fit) |
|----------|------|------|-------|-------|-------|--------------------|
| TTG_8_25 | 2.59 | 3.89 | 0.114 | 0.105 | 0.806 | 12.7 → 12.3 meV    |
| TTG_7_22 | 2.94 | 4.41 | 0.080 | 0.116 | 0.779 | 15.5 → 14.6 meV    |

i.e. `w_aa ≈ w_ab ≈ 0.08–0.12 eV` (standard interlayer tunneling) and `vF ≈ 0.78–0.81×`
the bare value. Contrast TTG_2_12 (out of range), where forcing a fit drives
`w_aa → 0.01` — an unphysical fudge compensating for BM breakdown, not real physics.

## Per-layer heterostrain is required for the K-point Dirac cone

The ML structures have a deliberate **biaxial lattice-constant scaling of one outer
layer (~0.4–0.5%)**. The plain BM model uses one lattice constant for all layers and
so omits this. Consequence (TTG_8_25): the unstrained continuum reproduces the overall
bands (Chamfer ~12 meV) but **opens a ~36 meV gap at supercell K where the ML data has
a clean Dirac cone** (ML K min|E| ≈ 3 meV). The aggregate RMS hides this — it only
shows up on a K-point zoom (`dirac_K.py`, `kpoint_check.py`).

Fix: `TTLGModel(..., scales=(s1,s2,s3))` scales each layer's lattice constant
(reciprocal lattice / K point), so the interlayer moiré q-vectors include the
heterostrain. A −0.4% scaling on the bottom layer collapses the K gap 36 → ~0 meV:

| model (TTG_8_25)        | K min\|E\| | Chamfer RMS |
|-------------------------|-----------|-------------|
| no strain               | 36 meV    | 12 meV      |
| **bottom layer −0.4%**  | **0.3 meV (Dirac cone)** | 10 meV |
| ML/DFT reference        | 3.1 meV   | —           |

with physical params `w_aa=0.132, w_ab=0.098, vfc=0.738`. So the BM model for these
relaxed asymmetric TTG needs **per-layer biaxial heterostrain**; with it, the small-angle
fit captures both the band envelope and the K Dirac cone. (`strain_scan.py` locates the
optimal δ; `fit_small.py … s1 s2 s3` fits with strain.)

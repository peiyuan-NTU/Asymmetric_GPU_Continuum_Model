# Asymmetric TTG — GPU / supermoiré continuum model

A Bistritzer–MacDonald (BM) **continuum model for _asymmetric_ twisted trilayer graphene**
(θ₁₂ ≠ θ₂₃), built to **quantitatively fit ML/DFT band structures**. Reference system:
**TTG_8_25** — a rigid (DFT-relaxation-free) supercell with adjacent twists **2.594° / 3.890°**.

> **Start here:** [`PROGRESS.md`](PROGRESS.md) is the authoritative status — conclusions, the
> definitive geometry, the step-by-step first-principles derivation, the best fit, and open
> problems. This README is the orientation / quickstart.

## Repository layout

| path | what |
|---|---|
| [`PROGRESS.md`](PROGRESS.md) | **conclusions & current status** (read first) |
| `model/ttlg_continuum.py` | **the model** — geometry, k-DOF bases, interlayer coupling, `TTLGModel`, `H_strain` |
| `model/step1_monolayer.py` | rigorous derivation ①: monolayer H(R)→H(k)→Dirac (ħvF, K) |
| `model/step2_moire.py` | rigorous derivation ②: moiré-BZ ↔ monolayer-K folding (L0→K, L1,L2→Γ) |
| `model/step3_extract_HS.py` | rigorous derivation ③a: interlayer H(R),S(R) from DFT h5 (non-orthogonal) |
| `model/step3_hankel_Tq.py` | rigorous derivation ③b: T(q)=FT of t(R), the BM tunneling w |
| `hpc/` | rack2 (a012, 64-core) parallel Chamfer fits (`parallel_fit*.py`), PBS scripts, fit logs (`ttgfit*.out`) |
| `scripts/` | analysis: geometry audit, per-layer strain/on-site extraction, fits, band overlays |
| `docs/` | `RESULT_TTG_8_25.md`, `STRAIN_LITERATURE.md`, the project memory note, old README |
| `data/` | `openmx.Band` (DFT reference bands), `correct_geom.npz`, `fit_result*.npz`, `strain_eps`, `HS_inter` |
| `figures/` | result plots — `final2.png` (best model), overlays, cone-shift, breakdown |

## The model in one paragraph

Each layer contributes a Dirac cone; interlayer tunneling couples cones whose momenta differ
by a moiré reciprocal vector. Because the fit is **linear** in the parameters,
`H(k) = w_aa·M_aa + w_ab·M_ab + vfc·D0(k)`, the structural matrices are precomputed once and
re-evaluated cheaply. Use `basis="super"`: it builds the basis on the **measured** supercell
reciprocal lattice `(b1s,b2s)` and places each cone at its **folded** position (L0→supercell K,
L1,L2→Γ) — independent of the noisy per-layer Dirac-K extraction that caused every early
failure. `H_strain(...)` adds the per-layer strain terms (pseudo-gauge / velocity / scalar)
and the intrinsic per-layer on-site `V_onsite`.

```python
from model.ttlg_continuum import TTLGModel
import numpy as np
b1s, b2s = ...                      # measured supercell reciprocal primitives (Å⁻¹)
m = TTLGModel(theta_list_deg=[-2.594, 0.0, 3.890], basis="super", super_b=(b1s, b2s),
              strain_eps=eps_list)  # eps_list: per-layer 2×2 strain tensors (optional)
# rigid structure => w_aa = w_ab = w ; per-layer vfc via V_onsite / the fit driver in hpc/
q, bands, pts = m.bands(b1s, b2s, w_aa=0.123, w_ab=0.123, vfc=0.866)
```

## Best fit (TTG_8_25, rigid)

Per-layer Fermi velocity is the key: the two **outer** layers share one vF, the **middle**
layer's effective vF is lower — this resolves the "single-vfc over-flattening" tension.

| vfc_outer (L0=L2) | vfc_mid (L1) | w | V_onsite [L0,L1,L2] | Chamfer RMS |
|---|---|---|---|---|
| **0.866** | **0.518** | **0.123 eV** | [−3.6, −76.5, −0.6] meV | **9.26 meV** |

(from `hpc/ttgfit3.out`; figure `figures/final2.png`.)

## Definitive geometry (from the structure generator)

Base a0 = 2.47 Å. Layer z-order `[L0,L1,L2] = [TBG_j top, TBG_i bottom, TBG_i top]`. Each
TBG's supercell sits at ψ=θ/2, so the **adjacent** twists are the averaged ones:
`θ₁₂=(θᵢ+θⱼ)/2`, `θ₂₃=θᵢ`; the weak **outer-outer** pair is `θ₁₃=θⱼ` and sets the supercell.
Cones fold as **L0→supercell K, L1,L2→Γ** (residual 0). See `PROGRESS.md §2`.

## Environment

- Model + analysis: Python (numpy, scipy, h5py, matplotlib).
- Heavy fits: HPC cluster `rack2`, node `hpc-cgq-a012`, PBS queue `qamd_cgq`, 64 cores
  (`multiprocessing.Pool`, ~17× speedup; see `hpc/`).
- DFT reference data (`openmx.Band`, h5 H/S) originates on host `rack`.

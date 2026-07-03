# Continuum (BM) fit of asymmetric TTG — TTG_8_25

Layers twisted by **[−1.297°, 0, +3.89°]** (= [−θ(25), 0, θ(8)]); two TBGs sharing the
middle layer: **L0–L1 = 1.297°** (near-magic, the 1× cell = supercell) and **L1–L2 = 3.89°**
(3× expanded → folds to supercell Γ). 11703-atom commensurate supercell, C6 about hex center.

## Final model: EXPLICIT supermoiré construction (`basis="super"`)

The breakthrough was separating **two things the old code conflated**:

1. **Folded Dirac cone positions** (the signature physics — what sets cone count/location).
2. **Interlayer coupling q-vectors** (what sets the actual moiré coupling / renormalization).

Built directly on the **measured DFT supercell reciprocal lattice** `b1s, b2s` (the only
trustworthy, moiré-scale input — the per-layer Dirac-K *extraction* is too noisy on the
strained L0). With `Ksc = (2 b1s + b2s)/3`:

| layer | folded cone position | basis shift |
|---|---|---|
| L1 | supercell Γ | 0 |
| L2 | supercell Γ | 0 |
| L0 | supercell K | −Ksc |

Coupling q-triples (exact supercell vectors, all land on-lattice — verified
`Ksc − R120·Ksc = b1s`, `Ksc − R240·Ksc = b1s+b2s`):

- **L1–L2** (3.89°, →Γ): `q = 2 b1s + b2s` (= 3·Ksc, a lattice vector) + 120° rotations
- **L0–L1** (1.297°, →K): `q = −Ksc` + 120° rotations

This gives the cones **exactly at the right places, with real interlayer coupling**:
```
Γ:  +0=L1, +0=L2     (two degenerate cones, pure L1/L2 character)
M:  (none)
K:  +0=L0            (one cone, pure L0 character)
```
Cone positions are now **locked by geometry** — fitting vfc/w changes only the slope and the
renormalization, never the positions.

## Setting vfc, w — by CONE VELOCITY, not Chamfer

ML Dirac-cone velocities (measured, `scripts_measure_vf2.py`):

| cone | pair | twist | ħv_F (eV·Å) | v_F/v_F⁰ |
|---|---|---|---|---|
| Γ | L1–L2 | 3.89° | 4.05 | 0.615× |
| K | L0–L1 | 1.297° | 2.43 | 0.368× |

The two cones have **different** velocities; the ratio v_K/v_Γ = 0.60 is the differential
renormalization (1.297° is near-magic → flattened more). **Chamfer-fitting over-flattens**
(it drives vfc→0.31 because flat bands cluster near E=0, giving a misleadingly low RMS).
Instead match the model's cone slopes (`scripts_cone_vel_super.py`):

```
vfc = 0.80     (bare ħv_F = 0.80 × 6.582 = 5.27 eV·Å)
w   = 0.11 eV  (= the standard BM / DFT interlayer value)
  -> model v_Γ = 4.09 (ML 4.05),  v_K = 2.63 (ML 2.43),  ratio 0.644 (ML 0.60)
```
The differential renormalization **emerges from w=0.11 alone** acting more strongly on the
1.297° pair — no per-pair fudge. Both params are physical/standard-BM.

Band envelope matches ML across ±0.15 (`FINAL_super_conematch.png`). Band-by-band Chamfer at
these physical params is ~32 meV — BM's intrinsic accuracy at 3.89° (the over-flattened
vfc=0.31 gives lower Chamfer 11 meV but the wrong cone slopes; ignore it).

## Reproduce (host `rack`, env `gpu_eig`, in `/tmp`)

```python
import numpy as np
from ttlg_continuum import TTLGModel, dirac_matrix, true_theta_list
Z = np.load("realK.npz"); b1s, b2s = Z["b1s"], Z["b2s"]   # DFT supercell reciprocal
m = TTLGModel(true_theta_list(8,25), basis="super", n_shells=12, super_b=(b1s,b2s))
# H(k) = w*(M_aa + M_ab) + vfc*dirac_matrix(m.pos, m.prefac, k);  vfc=0.80, w=0.11
```

## Files
- `ttlg_continuum.py` — `gen_kdof_super`, `build_interlayer_super`, `TTLGModel(basis="super")`.
- `scripts_build_super.py` (construction+cone check), `scripts_fit_super.py` (Chamfer fit/plot),
  `scripts_cone_vel_super.py` (cone-velocity match — the correct fitter),
  `scripts_measure_vf2.py` (ML cone velocities).
- `data/realK_TTG_8_25_{raw,fixed}.npz` (only `b1s,b2s` are used by the super construction).
- `FINAL_super_conematch.png`.

Open refinements: small cone-energy offsets (ML Γ −0.7, K −3.1 meV vs model 0) via middle-layer
on-site; chiral relaxation (w_AA<w_AB) to sharpen band-by-band; generalize past 3:1 for
TTG_7_22 / TTG_6_19.

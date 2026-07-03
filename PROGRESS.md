# Asymmetric TTG continuum model — progress, conclusions, open problems

Snapshot of a long investigation: build a Bistritzer–MacDonald (BM) continuum model that
quantitatively fits ML/DFT band structures of **asymmetric twisted trilayer graphene**
(θ₁₂ ≠ θ₂₃), test case **TTG_8_25** (a rigid, DFT-relaxation-free supercell).

Data lives on remote host `rack` (env `gpu_eig`); heavy fits were run on HPC cluster `rack2`
node `hpc-cgq-a012` (320-core AMD, PBS `qamd_cgq`, ~17× speedup). The generator code lives in
`…/moire_structure/supercell/graphene/`.

---

## 0. TL;DR — the current best model

Correct geometry (below) + **per-layer Fermi velocity** + middle-layer on-site:

| parameter | value | note |
|---|---|---|
| geometry | correct (see §2) | adjacent twists 2.594° / 3.89° |
| b_super (moiré recip) | 0.0665 Å⁻¹ | NOT the 0.0576 from rlat.dat (that basis is sheared) |
| vfc_outer (L0 = L2) | **0.866** | two outer layers share one vF; physical (≈ cone-velocity) |
| vfc_mid (L1) | **0.518** | middle layer's effective vF is lower |
| w (interlayer) | **0.123 eV** | standard, not railed |
| on-site [L0,L1,L2] | [−3.6, −76.5, −0.6] meV | middle layer deep (chemistry) |
| **Chamfer RMS** | **9.26 meV** | best of all attempts |

Figure: `figures/final2.png`. The cones are dispersive (not over-flattened); the −61 meV
middle-layer band at Γ is reproduced.

---

## 1. The single most important lesson

**Get the geometry from the GENERATOR CODE, not from extracting per-layer K from the structure.**
Per-layer Dirac-K extraction from the relaxed/strained atoms is numerically unreliable (BZ
corner/valley ambiguity → spurious ~2× factors, sheared reciprocal vectors). Every early failure
(messy bands, "8× too flat", vfc tension, the 1.297°-near-magic misinterpretation) traced back to
wrong geometry. The generator code is the ground truth.

## 2. DEFINITIVE geometry (read from asy_ttg_poscar_gen.py + tbg_gen.py + lib.py)

- Base graphene **a0 = 2.47 Å** (`graphene_60_hex_orgin.vasp` scale — NOT 2.46; the "L0 +0.43 %
  strain" chased for weeks was just this base constant).
- TBG_k: bottom layer 0°, top layer +θ(k); commensurate cell L(k)=a0/(2 sin(θk/2))=a0√(3k²+3k+1),
  N(k)=3k²+3k+1 cells; θ(k)=arccos[(3k²+3k+½)/(3k²+3k+1)].
- **TTG_i_j assembly (z-order):** L1 = TBG_j **top** (z=0); L2 = TBG_i **bottom** (z=d); L3 =
  TBG_i **top** (z=2d). TBG_i tiled m×m, TBG_j tiled n×n. Shared hex cell edge
  a_sh = (m·L(i)+n·L(j))/2 — **verified == POSCAR exactly for all 94 configs**.
- **CRITICAL — adjacent twists are NOT θ(i), θ(j).** Each TBG's supercell-a1 sits at ψ_k=θ(k)/2;
  aligning both TBGs to the shared cell adds (ψᵢ−ψⱼ)=(θᵢ−θⱼ)/2 to the L1-L2 twist. Therefore:
  - **θ₁₂ (L1-L2, adjacent) = (θ(i)+θ(j))/2**  (TTG_8_25 → **2.594°**)
  - **θ₂₃ (L2-L3, adjacent) = θ(i)**            (→ **3.89°**)
  - **θ₁₃ (L1-L3, OUTER-outer, next-nearest, weak) = θ(j)** (→ **1.297°**) — this sets the supercell.
  POSCAR-measured per-layer orientations confirm exactly (L1=−29.35°, L2=+28.05°, L3=−28.06°).
- Folding (p× tiling → p mod 3): L2/L3 (3.89°, 3×) → Γ; L1/L2 (2.594°, 2×) → K'; L1/L3 (1.297°,
  1×) → K = supercell. Net cone positions: **L1(z=0)→K, L2,L3→Γ** (folded), residual 0.00000.
- Heterostrain: L2=L3 identical (2.4694 Å, true commensurate, TBG_i uniformly scaled); L1=2.4706
  (+0.05 %, the only real heterostrain, lattice-matches the two TBGs). RIGID — no DFT relaxation,
  so **w_AA = w_AB** (no chiral term).
- Per-config geometry for all 94 TTGs: `…/moire_structure/…/ttg_geometry/TTG_<i>_<j>/` (README + JSON).

**Consequence for the model:** the earlier `true_theta_list=[−1.297,0,3.89]` and the `super`
construction (L0-L1 coupled at |Ksc|, the 1.297° outer scale) were geometrically WRONG — they
modeled the weak outer-outer pair as if it were adjacent. The "1.297° near-magic K cone" story is
false (2.594° is far from magic; any strong flattening is supermoiré, not a single near-magic TBG).

## 3. Rigorous H(R) → H(k) derivation (the "step by step" rebuild) — in progress

Building the continuum H(k) from real space, to nail the folding and (Step 3) go beyond first-shell BM.

- **Step 1 (done):** monolayer graphene H(R) (pz NN t0=−2.8 eV) → H(k)=[[0,h],[h*,0]],
  h(k)=t0(1+e^{−ik·a1}+e^{−ik·a2}). Dirac touch at K exact; ħvF=5.99 eV·Å =(3/2)|t0|a_cc.
  Code: `code/_step1_monolayer.py`.
- **Step 2 (done):** moiré-BZ ↔ monolayer-K relationship. From the three per-layer K's, adjacent
  moiré-q: |q₀₁|=2|Ksc|, |q₁₂|=3|Ksc|; supercell b_super is the common refinement
  (G_M(L0-L1)=2·b_super, G_M(L1-L2)=3·b_super). Fold: L0→K, L1,L2→Γ (residual 0). This is the
  TBG "K_top−K_bot = moiré-q" generalized to the 3-layer supermoiré.
  Code: `code/_step2_moire.py`.
- **Step 3 (in progress):** interlayer T(q) from the REAL DFT hopping, handling the NON-ORTHOGONAL
  LCAO basis. DFT h5 stores H(R) and S(R) (13 orb/C, pz = p1c index 4). Extracted interlayer pz-pz
  H(d) and S(d) vs in-plane distance (`code/extract_HS4.py`, data `data/HS_inter.npz`).
  - Interlayer H(d): on-top (dxy≈0) peak **1021 meV**, decays to 0 by ~4.5 Å. Identical for both pairs.
  - **Non-orthogonal correction:** effective orthogonal hopping t_eff = H − E_D·S with E_D = pz
    on-site = **−5.86 eV** (Dirac sits at the π-band center = pz on-site). Löwdin 1st order:
    H̃_AB ≈ H_AB − ε_pz S_AB. The correction is LARGE (S<0, E_D<0 → E_D·S>0 reduces t).
  - Hankel transform at |K|=1.696 Å⁻¹ (pooled, stabilized): **w(FT of H)=153 meV**,
    **w_eff(FT of H−E_D·S)=44 meV** (factor 0.29).
  - ⚠️ **Tension / open issue:** the empirical band fit wants w≈120 meV (≈ the H-only 153, ≈ standard
    BM 110) — NOT 44. The naive two-center t−E_D·S **over-corrects**, because a proper single-pz
    effective model requires the full 13-orbital, non-orthogonal Löwdin/Wannier downfolding (the
    σ and 2nd-zeta pz screen the correction), not the two-center formula. This is the "multi-orbital
    wall". **Do NOT use w_eff=44 blindly.** For now w≈0.12 (H-only-consistent) is the working value.
  - Diagnostics that FAILED before diagnosis: iterating all h5 keys is far too slow (~26 min);
    the working method is direct key construction `[Rx,Ry,0,i,j]` + O(1) lookup over a KDTree of
    atom images (`extract_HS4.py`), ~4 min for 4000 samples.
- **Step 4 (not done):** assemble the full H(k) using T(q) (first + higher shells) on the moiré
  basis. Higher shells beyond first-harmonic BM are the route to push below the ~9 meV residual.

## 4. Other established physics

- **Per-layer vfc (key result).** Rigid graphene → bare vF is identical for all layers, but the
  EFFECTIVE single-pz vfc differs by environment. Fit outcome (a012): vfc_outer(L0=L2)=0.866,
  vfc_mid(L1)=0.518 → RMS 9.26 (best). Constraining L0=L2 (physical) beats free per-layer (which
  over-fit L0≠L2). **Middle-layer lower vfc resolves the "vfc tension"**: a single vfc is driven by
  Chamfer to over-flatten (→0.5, flat cones), but with the middle layer free, the outer cones keep
  physical slope (0.87) AND w stays physical (0.123) AND RMS is lowest.
- **Middle-layer on-site.** DFT pz on-site: L0=−5.855, L1=−5.917, L2=−5.859 eV → middle layer
  **62 meV below** the outers (chemistry of being sandwiched). This is REAL: ML bands at Γ show a
  band cluster at −60.9 meV (the L1 cone), i.e. the Γ "cone" is two cones split ~60 meV (L1 at −61,
  L2 at −0.7). Earlier fits missed this; adding it dropped RMS from ~33 to ~13.
- **Strain in the continuum (literature, `STRAIN_LITERATURE.md`).** Isotropic strain → A_gauge=0,
  only a scalar deformation potential + velocity tensor; anisotropic/shear → pseudo-gauge field
  A ∝ (ε_xx−ε_yy, −2ε_xy) that shifts the Dirac point. Continuum needs NO commensuration (Bloch
  from the moiré tunneling), so the rigid-structure strain is a modelling input, not a requirement.
- **The Chamfer metric over-flattens** (rewards flat bands near E=0). Denser sampling drives vfc even
  lower. Judge vF by cone slope, not Chamfer alone.

## 5. Open problems / next steps

1. **Proper 13-orbital → single-pz downfolding** (Löwdin/Wannier of the non-orthogonal LCAO) to get
   the effective interlayer w and intralayer vF cleanly — resolves the w=44-vs-120 tension and the
   per-layer vfc origin. This is THE remaining rigor gap.
2. **Step 4: higher-shell T(q)** beyond first-harmonic BM — the route below the ~9 meV residual.
3. Generalize the corrected-geometry + per-layer-vfc model past the 3:1 case (TTG_7_22, TTG_6_19).
4. Optionally: strain→0 (unstrained, incommensurate) prediction via a rational approximant.

## 6. File map (this archive)

- `PROGRESS.md` (this file), `RESULT_TTG_8_25.md`, `STRAIN_LITERATURE.md`, `README.md`
- `memory/ttg-continuum-fit.md` — the persistent project memory
- `code/ttlg_continuum.py` — the model (gen_kdof_super/msl/glattice, build_interlayer*, H_strain,
  commensurate_real_K, TTLGModel)
- `code/_step1_monolayer.py`, `code/_step2_moire.py` — rigorous H(R)→H(k) derivation (Steps 1-2)
- `code/extract_HS4.py`, `code/hankel_stable.py` — Step 3 interlayer H/S + T(q) (non-orthogonal)
- `code/scripts_*.py` — geometry audit, per-layer strain/onsite extraction, fits, cone-velocity
- `code/parallel_fit*.py`, `code/pbs*.sh` — a012 parallel Chamfer fits (per-layer vfc)
- `data/*.npz` — correct_geom, HS_inter, strain_eps, realK (raw/fixed), fit results
- `figures/*.png` — final2 (best), L0_shift (strain→cone-shift), cmp_bands, overlays

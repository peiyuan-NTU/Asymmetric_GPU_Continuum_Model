# How continuum (BM) models handle lattice deformation / strain — literature synthesis

Deep-research survey (22 primary sources, 24 adversarially-verified claims). Applied to our
asymmetric-TTG problem (one outer layer L0 rescaled ~0.4% isotropic for DFT commensurability).

## The big picture

The **original Bistritzer–MacDonald model has NO strain** — two Dirac terms + a single
sublattice-independent tunneling `w`, three q-vectors. Everything below is an *add-on*.
Strain enters through a small, fixed set of terms. **Crucially: the continuum model needs NO
atomic commensuration** — Bloch's theorem holds because periodicity comes only from the moiré
tunneling Hamiltonian (BM PNAS 2011, verbatim). So our deliberate 0.4% rescale is a **DFT
necessity only**, *not* a continuum requirement. The BM model can use the true (incommensurate)
lattice constants directly.

## The explicit terms (per layer l, valley ξ=±)

Write each layer's deformation `E_l = S(ε_l) + T(θ_l)` (symmetric strain + antisymmetric twist).

**1. Intralayer pseudo-gauge field (Suzuura–Ando / Vozmediano)** — symmetry-fixed by C3v:
```
A ∝ (ε_xx − ε_yy , −2 ε_xy)          valley-odd: +A at K, −A at K'
   Bi-Yuan-Fu:   A = (√3/2a) β (ε_xx−ε_yy, −2ε_xy)
   Nam-Koshino:  A_x = ξ(3/4)(βγ0/ev)(u_xx−u_yy),  A_y = ξ(3/4)(βγ0/ev)(−2u_xy)
   β ≈ 3.14 (= a0/r0, bond-length convention) or ≈2 (∂ln t/∂ln a); γ0≈2.7 eV, v=(√3/2)aγ0
```
→ **Isotropic biaxial strain (ε_xx=ε_yy, ε_xy=0) gives A = 0.** No pseudomagnetic field.

**2. Scalar deformation potential** (the term that survives for isotropic strain):
```
V_S = g (ε_xx + ε_yy)        g ≈ 3–4 eV  (MAGNITUDE & SIGN genuinely contested)
```
Often omitted in TBG papers (Bi-Yuan-Fu drop it), but for an isotropically rescaled layer it
is the **only** single-layer strain term left → it shifts that layer's Dirac **energy**.

**3. Anisotropic Fermi-velocity tensor** (the loose "v→v(1+ε)"):
```
v_ij = v0[ δ_ij − (β/4)(2u_ij + δ_ij u_kk) + ũ_ij ]      (de Juan-Mañes-Vozmediano)
realized in the moiré block as:  H_l(k) = −(ℏv_F/a)(I + E_l^T)(k − D_{l,ξ})·(ξσ_x, σ_y)
```

**4. Dirac-momentum shift** (how K moves — the key one for us):
```
D_ξ = (I − E^T) K_ξ − ξ A           (Bi-Yuan-Fu Eq.5),  K_± = (2G1+G2)/3
```
The geometric `(I−E^T)K` piece is **exactly the channel through which an isotropically
rescaled layer shifts its Dirac point** — even with A=0.

**5. Moiré geometry deformation** (how the q-vectors change):
```
g_i ≈ E^T G_i      (moiré reciprocal vectors; real-space a_i ≈ E^{-1} A_i)
heterostrain split:  E₂ = −E₁ = ½E  (only RELATIVE deformation matters at small twist)
```

**6. Relaxation → w_AA < w_AB** (Koshino/Nam, Carr et al.):
```
single t0=0.104 eV  →  AA: t = t0(1−2α),  AB: t' = t0(1+α)    (coincide when u⁻=0)
interlayer term:  V[δ] = Σ_j 2V0 cos[ G^M_j·r + a*_j·(u^(2)−u^(1)) ]
```
displacement fields u^(l)(r) from minimizing elastic + adhesion energy.

## Direct application to our TTG problem

**(a) Why L0's cone position is so sensitive (resolves last session's puzzle).**
The K-shift is `δK = (I−E^T)K`, i.e. `|δK| ≈ ε·|K|`. The supermoiré-K scale is
`|Ksc| ≈ 2|K|sin(θ/2)`, so the *fractional* cone offset is amplified by
```
|δK| / |Ksc| ≈ ε / (2 sin(θ/2)) ≈ ε × |K|/|Ksc| ≈ ε × 44   (for θ_L0-L1 ≈ 1.3°)
```
0.4% strain → ~18% of |Ksc| — **matching our measured 23% offset at s=1.0043.** So the
literature mechanism quantitatively explains why the cone position is a knife-edge condition.

**(b) The cone-ENERGY offsets (ML Γ −0.7, K −3.1 meV) are the SCALAR potential.**
L0's isotropic strain gives A=0 but `V_S = g(ε_xx+ε_yy) ≈ g·2ε` → a rigid energy shift of
L0's Dirac. This (not just a middle-layer on-site) is the literature origin of our cone-energy
offsets. Since g's magnitude is contested, **treat V_S as a fit parameter pinned to DFT.**

**(c) We do NOT need the 0.4% strain in the continuum model.**
The continuum model is commensuration-free. The honest unstrained system = true lattice
constants, E_L0 = 0. The 0.4% was only to give DFT a finite cell. So the *physical* deliverable
is the E_L0=0 model; the strained model is only for validating against the strained ML bands.

**(d) Correct way to put our strain in (isotropic ≠ heterostrain split).**
A deliberate isotropic rescale of ONE layer is a **pure single-layer dilation** (homostrain-
like), NOT the antisymmetric ±½E heterostrain. Enter it as a per-layer `E_L0 = ε·I` that:
  - shifts K_L0 via `(I−E^T)K`  (moves the cone — the dominant effect),
  - deforms the L0-related moiré q-vectors via `g_i = E^T G_i`,
  - adds scalar `V_S = 2gε` to L0 (cone-energy shift),
  - contributes **~0 gauge field**.
Do NOT force it through the ±½E machinery.

**(e) If the real relaxation is anisotropic**, that part DOES give a gauge field
`A ∝ (ε_xx−ε_yy,−2ε_xy)` that *moves* the Dirac point (valley-odd) — a candidate for the
residual formula-vs-measured geometry mismatch we saw. Worth extracting the full strain tensor
(not just the isotropic scale) from the relaxed structure.

## Caveats (load-bearing)

- **Convention consistency**: β≈2 (∂ln t/∂ln a) and β≈3.14 (a0/r0) are different conventions,
  not a contradiction; pair β with the matching prefactor and your chosen (v_F, a, γ0). Don't mix.
- **Scalar g contested**: sign & magnitude disputed (arXiv:2009.03035). It's the ONLY surviving
  isotropic-strain term for us → pin to DFT, don't trust a literature number.
- **No TTG-specific continuum Hamiltonian in the verified set** — all 24 claims are bilayer.
  How two moiré q-sets + two tunneling matrices combine for two-angle TTG, and whether L0-strain
  couples the two moiré patterns, is an open construction (our `super`/`msl` code is our own).
- **Commensuration-free is an approximation**: valid in small-angle/weak-coupling (neglecting
  large-momentum Umklapp); bounds quantitative accuracy, not the principle. (Our MSL basis
  explosion is the practical price of a near-commensurate approximant — use a rational approximant.)

## Key references
- Bistritzer & MacDonald, PNAS 108, 12233 (2011) — baseline BM, no strain; commensuration-free.
- Suzuura & Ando; Vozmediano, Katsnelson, Guinea, Phys. Rep. 496, 109 (2010) — strain gauge field.
- de Juan, Mañes, Vozmediano, PRB 87, 165131 (2013) — velocity tensor v_ij.
- **Bi, Yuan, Fu, PRB 100, 035448 (2019)** — heterostrain in TBG continuum (D_ξ, g_i=E^T G_i). Most directly relevant.
- Nam & Koshino, PRB 96, 075311 (2017); Koshino & Nam, PRB 101, 195425 (2020) — relaxation, w_AA<w_AB, per-layer H block.
- Carr, Fang, Zhu, Kaxiras, PRR 1, 013001 (2019) — ab-initio relaxation A_i(r) in the Dirac block.
- Huder et al., PRL 120, 156405 (2018) — coins "heterostrain" (atomistic, not continuum).
- Guinea & Walet, arXiv:1903.00364 — strain/relaxation in TBG continuum.

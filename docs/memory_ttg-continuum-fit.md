---
name: ttg-continuum-fit
description: Fitting a BM continuum model to ML/DFT asymmetric-TTG bands; data on rack; BM only valid both angles ≲5°
metadata: 
  node_type: memory
  type: project
  originSessionId: 08668555-e430-4e80-bfde-439c3b4ef8ae
---

Goal: write a continuum (Bistritzer–MacDonald) model that fits ML-predicted DFT
band structures of **asymmetric** twisted trilayer graphene (θ₁₂ ≠ θ₂₃).

**Data (remote host `rack`, conda env `gpu_eig`):**
- ML/DFT bands: `/home/peiyuan/gpu_eig/scale_results_correctK/<tag>/openmx.Band`
  (50 bands × 150 k-pts, Γ-M-K-Γ, energies in **Hartree**, E_F in header line 1;
  produced by GPU-Lanczos on an ML-predicted DFT tight-binding H, 13 orb/C).
- geometry: `/home/peiyuan/poscar_batch/<tag>/diag/rlat.dat` (ttg27 → `ttg27_dft/diag_dft/`),
  = 2π·inv(lattice)ᵀ in **Å⁻¹**.
- existing MATLAB BM supermoiré model: `/home/peiyuan/ttlg/` (+ `data/<tag>_bm_supermoire_bands.mat`).

**Angle convention:** `TTG_i_j`: θ(n)=arccos[(3n²+3n+0.5)/(3n²+3n+1)]; θ₂₃=θ(i),
θ₁₂=(θ(i)+θ(j))/2; layer orientations [-θ₁₂,0,θ₂₃]. Because i is small, θ₂₃ is large
(i=2 → 13.17°). ttg27 = (i,j)=(2,7), special-named/pathed.

**Key finding:** BM is a small-angle theory; the dataset mostly lies OUTSIDE its
validity. Band error rises monotonically with twist and saturates ~100 meV at large
angle. BM works only when BOTH angles ≲5°: TTG_8_25 (2.6/3.9°) → 13 meV with physical
params (w_aa≈w_ab≈0.11 eV, vF≈0.8×); TTG_7_22 (2.9/4.4°) → 15 meV. Large-angle "fits"
drive w_aa→0.01 (unphysical fudge). TTG_12_37 (1.8/2.7°, best BM case) ML calc FAILED
(cuDSS ALLOC; could retry with gpu_lanczos_full_band_v5_40gb / managed).

**Per-layer heterostrain (key):** the ML structures scale one outer (bottom) layer's
lattice constant by ~0.4–0.5% (biaxial). Plain BM (one lattice constant for all layers)
omits this → reproduces the band envelope (~12 meV Chamfer) but opens a ~36 meV gap at
supercell K where ML has a clean Dirac cone (≈3 meV). Adding per-layer scaling to the
continuum (`TTLGModel(..., scales=(s1,s2,s3))`; bottom −0.4%) collapses the K gap to
~0.3 meV and recovers the Dirac cone, RMS→10 meV, params w_aa=0.13,w_ab=0.10,vfc=0.74.
Diagnose Dirac cones per-k with `kpoint_check.py`/`dirac_K.py`; the aggregate RMS hides
this. (User's own insight — the lattice scaling was a deliberate construction choice.)

**DEFINITIVE GEOMETRY — read from the GENERATOR code (../moire_structure/supercell/graphene/
asy_ttg_poscar_gen.py + tbg_gen.py + lib.py), supersedes all earlier angle guesses:**
Base graphene **a0=2.47** (graphene_60_hex_orgin.vasp scale — NOT 2.46; the "L0 +0.43% strain"
I chased was just this base constant). TBG_k: bottom 0°, top +θ(k); commensurate cell L(k)=
a0/(2sin(θk/2))=a0·√(3k²+3k+1), N(k)=3k²+3k+1. TTG_i_j: **L1=TBG_j TOP (z=0), L2=TBG_i BOT (z=d),
L3=TBG_i TOP (z=2d)**; TBG_i tiled m×, TBG_j tiled n×; shared hex cell a_sh=(m·L(i)+n·L(j))/2
(VERIFIED = POSCAR exactly, all 94 configs). **CRITICAL: the ADJACENT twists are NOT θ(i),θ(j).**
Each TBG_k supercell-a1 sits at ψ_k=θ(k)/2; aligning both to the shared cell adds (ψi−ψj)=
(θi−θj)/2 to L1-L2. So **θ12(L1-L2,adjacent)=(θi+θj)/2, θ23(L2-L3,adjacent)=θ(i), and the
θ(j)≈1.297° angle is the OUTER-OUTER (L1-L3, next-nearest, WEAK) twist** (it sets the supercell).
For TTG_8_25: L1-L2=2.594°, L2-L3=3.89°, L1-L3=1.297° (POSCAR-measured twists confirm exactly).
Folding (p× → p mod 3): L2/L3(3.89°,3×)→Γ, L1/L2(2.594°,2×)→K', L1/L3(1.297°,1×)→K=supercell.
Heterostrain: L2=L3 IDENTICAL (2.4694, true commensurate, TBG_i uniformly scaled); L1=2.4706
(+0.05%, the only real heterostrain — to lattice-match the two TBGs). Per-layer atoms L1=2N(j)n²,
L2=L3=2N(i)m². Full per-config geometry: `moire_structure/.../ttg_geometry/TTG_<i>_<j>/{README.txt,
geometry.json}` (script scripts_ttg_geometry_perfolder.py; 94 folders).
**CONSEQUENCE — the continuum model used WRONG geometry:** true_theta_list=[−1.297,0,3.89] and
super's L0-L1 coupling at q=−Ksc (|Ksc|≈1.3° scale) modeled the 1.297° OUTER-OUTER pair as if it
were the adjacent L0-L1; the real adjacent L0-L1 is 2.594°. The "1.297° near-magic K-cone" story
is WRONG (2.594° is far from magic; the K-cone flattening must come from the SUPERMOIRE, not a
near-magic single TBG). The earlier fit "worked" only because vfc/w/on-site absorbed the geometry
error (likely source of the ~13-36 meV residual and the vfc 0.65-vs-0.8 tension). REBUILD with
adjacent twists [L0-L1=2.594°, L1-L2=3.89°] + outer 1.297° as a weak channel.

**(SUPERSEDED) earlier ANGLE-CONVENTION note (from trilayer_lattice_match.xlsx) — turned out WRONG:**
the MATLAB ttlg model `tag_theta_list` AVERAGES the twists ([-（θi+θj)/2,0,θi]) — WRONG.
True twists are θ(i) and θ(j) directly: use `true_theta_list(i,j)=[-θ(j),0,θ(i)]`. For
TTG_8_25 that's [-1.297°,0,3.89°] (=θ(25),θ(8); ratio 3:1 = the xlsx m:n=3,1). Commensurate
via moiré recip b_M=√3|q|: b_M(1.297°)=b_super (n=1, exact, L1-L2), b_M(3.89°)=3·b_super
(m=3, L0-L1, strained). With true angles + L0 strain 0.996 + standard params, the three
Dirac CONE POSITIONS match ML (Γ -0.7, K 2.9 vs ML -0.7,-3.1); two valleys (TRS: eig at -q)
give K 2-fold. No 4-fold at Γ — the two cones are energy-SHIFTED by layer environment
(middle-layer pz on-site is 62 meV below outer, extracted from diag/hamiltonians_pred.h5).

**RESOLVED — THE REAL BUG WAS GEOMETRY (per-layer K at wrong BZ corners):** the
DFT-extracted per-layer Dirac K's (`/tmp/realK.npz` on rack: K0,K1,K2) landed on BZ
corners ~57–60° apart, so |K0-K1|=1.63, |K1-K2|=1.61 (≈|K| graphene scale) instead of
the moiré scale (~0.04, |b_super|=0.0576). Then `gen_kdof_glattice` built g1=(K1-K2−R120·)/3
≈0.93/Å (graphene), NOT ≈0.067/Å (moiré) → basis at the wrong scale → the L0-L1 (1.297°,
near-magic) interlayer coupling fell OFF the g-lattice and silently dropped (M_ab L0-L1 nnz
1412 vs L1-L2 3684; L0 bands came out PURE L0 = decoupled). No L0-L1 coupling = no near-magic
flattening = wrong bands. **Fix = `commensurate_real_K(K0,K1,K2)` in ttlg_continuum.py:**
(1) rotate K0,K2 to the same corner as K1 (pick min-dist among 6×60° rotations); (2) derive
the strained outer-layer Dirac commensurately `K0=(4·K1−K2)/3` (since for exact 3:1 the moiré
q's are parallel, q01=q12/3). This makes ALL THREE L0-L1 coupling dirs land exactly on the
g-lattice (s0→lattice, s1→+g1, s2→+g1+g2); ratio |K1-K2|/|K0-K1|=3.000, M_ab nnz balanced
(4052 vs 3684), L0 bands now layer-mixed. Bands then fill ML's envelope correctly.
Pipeline: `K=commensurate_real_K(*raw); TTLGModel([0,0,0],basis="g",n_shells=10,K_real=K)`.

**ML CONE VELOCITIES (measured by continuity-tracking the two branches out of each Dirac
point, `scripts_measure_vf2.py`):** Γ cone (L1-L2, 3.89°, folded 3×→Γ) ħvF=4.05 eV·Å =
**0.615×** bare; K cone (L0-L1, 1.297°, →supercell K) ħvF=2.43 eV·Å = **0.368×** bare. The
1.297° pair is near-magic (1.05°) → strongly flattened, exactly as physics demands. (NB the
two pairs have DIFFERENT velocities; a single effective vF can't fit both — the earlier
Chamfer-driven vfc≈0.28 was below BOTH, i.e. metric over-flattening on broken geometry.)
Do NOT cone-track the MODEL spectrum: in the dense coupled bands the tracker jumps bands and
gives garbage (vG/vK swing wildly with tiny param changes) — use the band overlay + Chamfer.

**FINAL MODEL = EXPLICIT supermoire construction `TTLGModel(...,basis="super",super_b=(b1s,b2s))`
(supersedes commensurate_real_K & the fix_best Chamfer fit).** Key insight: the old code
CONFLATED (a) folded Dirac cone positions (the signature) with (b) interlayer coupling q's.
`fix_best` (vfc=0.711 Chamfer on commensurate_real_K geometry) had balanced coupling but
its cones drifted OFF Γ/K to k33-39,k102-120 (corner-rotation moved them) — user caught it.
The clean fix builds on the measured supercell reciprocal b1s,b2s only (per-layer K
extraction too noisy) and SEPARATES the two: fold positions L1,L2->Γ(shift 0), L0->K
(shift -Ksc); coupling q-triples are exact supercell vectors L1-L2 q=2b1s+b2s(=3Ksc)+rot,
L0-L1 q=-Ksc+rot (all land on-lattice: Ksc-R120Ksc=b1s, Ksc-R240Ksc=b1s+b2s). Result:
cones EXACTLY at Γ(+0=L1,+0=L2 pure) and K(+0=L0 pure), AND both pairs coupled
(M_ab nnz 1628/1472 balanced). Cone positions are LOCKED by geometry — fitting vfc/w
only moves slopes, never positions. Functions gen_kdof_super/build_interlayer_super in
ttlg_continuum.py.

**SET vfc,w BY CONE VELOCITY, NOT CHAMFER (Chamfer over-flattens: drives vfc->0.31 since
flat bands cluster at E=0, fake-low RMS 11meV with wrong slopes).** Match model cone slopes
to ML (`scripts_cone_vel_super.py`): **vfc=0.80, w=0.11** -> v_Γ=4.09 (ML 4.05), v_K=2.63
(ML 2.43), ratio 0.644 (ML 0.60). Both PHYSICAL (vfc bare 0.80×, w=0.11 standard). The
differential renorm (Γ 0.62× vs K 0.37×) EMERGES from w=0.11 alone (1.297° pair flattened
more) — no per-pair fudge. Band-by-band Chamfer ~32 meV at these params = BM intrinsic limit
at 3.89° (envelope+cones right, dense bands not perfectly aligned). Figure
`FINAL_super_conematch.png`. Deliverable doc `ttg_fit/RESULT_TTG_8_25.md`.

**DFT PARAMETER EXTRACTION (from diag/hamiltonians_pred.h5 + overlaps.h5, keys
[Rx,Ry,Rz,i,j], 13 orb/C = s,s,p,p,d; pz = p1c index 4):**
- Interlayer pz-pz hopping IDENTICAL for L0-L1 and L1-L2 (clean t(d): ~1000 meV at AA →
  0 by 4.5 Å). BM w via Hankel transform w=(2π/A_cell)∫t(d)J0(|K|d)d·dd = 145 meV (both
  pairs), vs standard 110 — only ~30% bigger. So NO trilayer hopping asymmetry; the
  layer asymmetry is the on-site (middle layer pz 62 meV below outer).
- vF extraction BLOCKED by multi-orbital basis: single-zeta p1c gives t0=4.3 eV, s0(NN
  overlap)=0.34 (both too big — p1c is the contracted zeta, not the physical π orbital
  which is a p1+p2 combination). Getting effective vF/w cleanly needs a Wannier/Löwdin
  downfolding of the double-zeta 13-orbital non-orthogonal LCAO to an effective single-pz
  TB. Not done.

**TWO WALLS (both now resolved/understood):**
1. L0 geometry — was the REAL blocker; not "snap vs no-snap" but per-layer K at wrong BZ
   corners (see RESOLVED section). `commensurate_real_K` fixes it cleanly (no snap/align hacks).
2. multi-orbital vF — did NOT need full LCAO downfolding: fitting vfc on the corrected
   geometry lands at 0.711 (physical), and the two ML cones (0.615×, 0.368×) are consistent
   with bare~0.71× + w-renormalization. A Löwdin downfold would only refine this.
Lesson: the messy bands / "8× too flat" / vfc~0.3 were ALL symptoms of the broken K-corner
geometry, not real physics. Once geometry is commensurate, standard BM params fit.

**STRAIN-AWARE EXTENSION (literature survey in STRAIN_LITERATURE.md + impl in TTLGModel.H_strain):**
Continuum models add strain on top of bare BM as: pseudo-gauge field A=(√3/2a)β(εxx−εyy,−2εxy)
(valley-odd; ISOTROPIC strain → A=0), scalar deformation potential V_S=g·tr(ε), velocity tensor
(I+ε), Dirac shift D=(I−Eᵀ)K−ξA, moiré recip g_i=EᵀG_i; relaxation → w_AA<w_AB. **Continuum needs
NO commensuration** (Bloch from moiré tunneling) → the 0.4% rescale is a DFT necessity only.
Implemented `TTLGModel(...,basis="super",strain_eps=[e0,e1,e2],beta=3.14).H_strain(q,w,w,vfc,
g_scalar,strain_scale,gauge,vel)`. Per-layer strain extracted from relaxed structure
(`scripts_extract_eps.py`→ data/strain_eps_TTG_8_25.npz): **L0 = clean isotropic +0.43% (scatter 0,
the deliberate rescale, A=0); L1,L2 = small relaxation, |a| anisotropy ~0.1-0.3%**.
RESULTS: (1) cone POSITIONS already correct via measured b_super (isotropic strain+twist implicit;
per-layer-K direction extraction is UNRELIABLE — corner/valley ambiguity gives spurious ~2× factors,
so never fold cones from extracted K, only from b_super). (2) cone ENERGIES: V_S with **g≈−0.9 eV**
reproduces ML's K-cone 2.4 meV below Γ-cone (ML Γ −0.7, K −3.1) — L0 has the largest isotropic
strain so its (K) cone shifts most. (3) velocity tensor negligible. (4) UNIFORM gauge OFF: the
extracted anisotropic strain over-splits Γ by ~14 meV but ML shows none → it is position-dependent
relaxation MODULATION, not uniform strain; belongs in w_AA<w_AB, not a uniform Dirac shift.
Cone-position sensitivity to strain is ~44× amplified (|K|/|Ksc|): 0.4% strain → ~18% of |Ksc|
offset (matches measured 23%), because D=(I−Eᵀ)K. Open: add w_AA<w_AB relaxation; strain→0 unstrained
prediction needs the incommensurate moiré (rational approximant; naive MSL basis explodes).

**PER-LAYER ON-SITE (CONFIRMED REAL, important): pz on-site (p1c diag of hamiltonians_pred.h5,
`scripts_extract_onsite.py`): L0(bottom outer)=−5.855, L1(middle)=−5.917, L2(top outer)=−5.859 eV
→ middle layer is 62 meV BELOW the outers; the two outers differ by only 3.4 meV (L2 vs L0).**
This is NOT an overlap artifact — ML/DFT bands at supercell-Γ show a band cluster at exactly
**−60.9 meV** (plus −20.3, and the CNP cone at −0.7), i.e. the Γ "cone" is actually TWO cones
split by ~60 meV: L1-derived at −61 meV and L2-derived at −0.7 meV. So the cone-energy picture is:
L1(Γ) −61, L2(Γ) −0.7, L0(K) −3.1 meV. Added as `TTLGModel.H_strain(..., V_onsite=[V0,V1,V2])`
(intrinsic per-layer on-site, eV; default ref L0=0 → [0,−0.0617,−0.0034]). Model with it reproduces
the −61 meV L1 band at Γ that plain BM/super lacked. (Earlier I wrongly fit V_S g≈−0.9 to a single
"Γ −0.7" cone — that ignored the −61 band; the −61 is the dominant on-site feature, V_S is only the
small residual.) The 62 meV is the middle-layer chemical-environment shift (sandwiched pz).

**FULL RE-FIT WITH ON-SITE (`scripts_full_fit.py`, symmetric Chamfer ±70 meV incl. the −61 band,
fit vfc,w,V_onsite×3): RMS 32.7→13.0 meV. BEST vfc=0.649, w=0.122, V_onsite=[L0 −3.8, L1 −65.5,
L2 −0.8] meV** (data/full_fit_TTG_8_25.npz; figure final_overlay.png). The fitted on-site lands
right on the DFT/ML values (L1 −65≈DFT −62≈ML −60.9; L0 −3.8≈ML K −3.1; L2 −0.8≈ML −0.7) — i.e.
the on-site is PHYSICAL, not a fudge, and adding it (the −61 L1 band) was the key missing piece
that dropped RMS from ~33 to 13. w=0.122 = standard DFT value. vfc=0.649 is the band-Chamfer
optimum; note tension: cone-velocity matching prefers vfc≈0.80 (right cone SLOPES, v_Γ=4.05) while
band-position Chamfer prefers ≈0.65 (slightly flat slopes) — the usual slope-vs-density tradeoff,
both far from the over-flattened 0.31. Final model = super geometry + V_onsite + strain(vel) via
TTLGModel.H_strain(q,w,w,vfc,V_onsite=[...],vel=True,gauge=False).

**Deliverable:** Python package in repo `ttg_fit/` — `ttlg_continuum.py` (validated
port of the MATLAB model, eigenvalues match to 1e-13, ndof=5553 at max_k=4),
`fit_small.py` (recommended fitter: scalar symmetric-Chamfer + Nelder-Mead),
`breakdown.py` (error-vs-angle map), `angle_table.py`, README with full details.
Pitfalls learned: one-sided nearest-neighbour metric is gameable; matched-index is
count-sensitive; **symmetric Chamfer in a CNP window + scalar optimizer** is robust.
H is linear in params: H = w_aa·M_aa + w_ab·M_ab + vfc·D0(k) (build geometry once).

"""Step 3b: Fourier-transform the real-space interlayer hopping t(R) -> T(q), i.e. the BM
tunneling amplitude w = T(|K|).

Consumes /tmp/HS_inter.npz from step3_extract_HS.py. In BM the tunneling connects layer-1
and layer-2 Dirac states with atomic-scale momentum ~|K|, so w = t~(|K|) = the 2D Fourier
transform of the interlayer hopping evaluated at the graphene K magnitude |K|=4pi/(3a0):
    w = (2 pi / A_cell) * integral_0^inf t(d) J0(|K| d) d dd     (Hankel transform, J0).
Both interlayer pairs are the SAME graphene-graphene coupling, so we POOL them and bin
finely in d to smooth the integrand (the near-on-top region dominates and is noisy per-pair).

Reports w from H-only and from the non-orthogonal t_eff = H - E_D*S. RESULT (TTG_8_25):
  w(H-only) = 153 meV (consistent with the empirical fit w~123 and standard BM ~110),
  w_eff(H - E_D*S) = 44 meV.  OPEN ISSUE: the naive t_eff OVER-corrects (44 would nearly
  decouple the layers); a proper 13-orbital->single-pz Loewdin downfolding is required.
  For now use w ~ 0.12 eV (H-only-consistent)."""
import numpy as np
from scipy.special import j0
Z=np.load("/tmp/HS_inter.npz"); rows=Z["rows"]; eps=float(Z["eps_pz"])
a0=2.47; Kmag=4*np.pi/(3*a0); Acell=np.sqrt(3)/2*a0**2
# POOL both pairs (physically identical graphene-graphene interlayer coupling)
dxy=rows[:,1]; H=rows[:,2]; S=rows[:,3]; teff=H-eps*S
print(f"|K|={Kmag:.4f}  A_cell={Acell:.3f}  E_D={eps:.4f}  N_pooled={len(rows)}")
# fine radial bins 0..5, mean per bin -> smooth t(d), s(d)
edges=np.arange(0,5.01,0.1); dc=0.5*(edges[:-1]+edges[1:])
def prof(v):
    out=np.full(len(dc),np.nan)
    for b in range(len(dc)):
        m=(dxy>=edges[b])&(dxy<edges[b+1])
        if m.sum()>=2: out[b]=v[m].mean()
    return out
tH=prof(H); tS=prof(S); tE=prof(teff)
def hankel(dc,t):
    m=~np.isnan(t); return 2*np.pi/Acell*np.sum(t[m]*j0(Kmag*dc[m])*dc[m]*0.1)
wH=hankel(dc,tH)*1000; wE=hankel(dc,tE)*1000; wS=hankel(dc,tS)*1000
print(f"\nw (FT of H only)        = {wH:+.1f} meV")
print(f"w_S (FT of S)*E_D       = {wS*eps:+.1f} meV")
print(f"w_eff (FT of H - E_D*S) = {wE:+.1f} meV   corr {wE/wH:.3f}")
print("\nradial t(d) [meV] pooled smooth (dxy: H, E_D*S, t_eff):")
for b in range(len(dc)):
    if not np.isnan(tH[b]) and dc[b]<=4.6 and (b%2==0):
        print(f"  {dc[b]:.2f}: H={tH[b]*1000:+7.1f}  E_D*S={eps*tS[b]*1000:+7.1f}  t_eff={tE[b]*1000:+7.1f}")
# also report peak (on-top) and the fraction of integral from dxy<2.4
mnear=dc<2.4
print(f"\non-top peak H(dxy~0)={np.nanmax(np.abs(tH))*1000:.0f}meV")
print(f"Hankel contribution dxy<2.4: {hankel(dc[mnear],tH[mnear])*1000:.1f} of {wH:.1f} meV (H-only)")

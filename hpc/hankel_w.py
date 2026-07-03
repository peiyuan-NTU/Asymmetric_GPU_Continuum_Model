import numpy as np
from scipy.special import j0
Z=np.load("/tmp/HS_inter.npz"); rows=Z["rows"]; eps=float(Z["eps_pz"])
a0=2.47; Kmag=4*np.pi/(3*a0)   # graphene |K| = 4pi/(3a0)
Acell=np.sqrt(3)/2*a0**2       # graphene cell area
print(f"|K|={Kmag:.4f} 1/A   A_cell={Acell:.3f} A^2   eps_pz(E_D)={eps:.4f}")
def hankel(dxy,t,dmax=5.0,nb=100):
    bins=np.linspace(0,dmax,nb+1); w=0.0
    for b in range(nb):
        m=(dxy>=bins[b])&(dxy<bins[b+1])
        if m.sum():
            dd=0.5*(bins[b]+bins[b+1]); w+=t[m].mean()*j0(Kmag*dd)*dd*(bins[1]-bins[0])
    return 2*np.pi/Acell*w
for pair,nm in [(0,"L0-L1"),(1,"L1-L2")]:
    r=rows[rows[:,0]==pair]; dxy=r[:,1]; H=r[:,2]; S=r[:,3]; teff=H-eps*S
    wH=hankel(dxy,H)*1000; we=hankel(dxy,teff)*1000
    print(f"\n{nm}: n={len(r)}  |H|max={np.abs(H).max()*1000:.0f}meV at dxy={dxy[np.argmax(np.abs(H))]:.2f}")
    print(f"   w (FT of H only)          = {wH:+.1f} meV")
    print(f"   w_eff (FT of H - E_D*S)   = {we:+.1f} meV   <-- non-orthogonal-corrected tunneling")
    print(f"   correction factor w_eff/w = {we/wH:.3f}")

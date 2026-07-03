"""Step 3a: extract the interlayer pz-pz Hamiltonian H(R) AND overlap S(R) from the DFT
h5 files, handling the NON-ORTHOGONAL LCAO basis.

Runs on host `rack` (needs the DFT diag output). The h5 store the full 13-orbital/C
non-orthogonal tight-binding H(R) and S(R); pz = OpenMX p1c orbital, index PZ=4. Direct
key construction `[Rx, Ry, 0, i+1, j+1]` + O(1) lookup over a KDTree of atom images (R in
{-1,0,1}^2) -- iterating all h5 keys is ~100x too slow. Samples 50 atoms/layer.

For each adjacent interlayer pz-pz pair it records (pair, in-plane dist dxy, H, S), where
pair 0 = L0-L1, pair 1 = L1-L2. The effective ORTHOGONAL tunneling used downstream is
    t_eff(R) = H(R) - E_D * S(R),   E_D = pz on-site eps_pz (Dirac sits at the pi-band
center = pz on-site) ~ -5.86 eV.  Loewdin 1st order: H~_AB = H_AB - eps_pz S_AB. The
correction is large (S<0, E_D<0 -> E_D*S>0 reduces t). -> /tmp/HS_inter.npz (rows, eps_pz).
See step3_hankel_Tq.py for the Fourier transform to T(q). NOTE (open issue): the naive
two-center t-E_D*S OVER-corrects w; a proper 13-orbital->pz Loewdin downfolding is needed."""
import numpy as np, h5py, time
from scipy.spatial import cKDTree
D="/home/peiyuan/poscar_batch/TTG_8_25/diag"
sp=np.loadtxt(f"{D}/site_positions.dat"); sp=sp if sp.shape[0]==3 else sp.T; xyz=sp.T
z=xyz[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); layer=np.digitize(z,bnds)
lat=np.loadtxt(f"{D}/lat.dat"); A=lat[:2,:2]; PZ=4
imgs=[]; meta=[]
for Rx in(-1,0,1):
  for Ry in(-1,0,1):
    sh=Rx*A[0]+Ry*A[1]
    for jj in range(len(xyz)): imgs.append(xyz[jj,:2]+sh); meta.append((jj,Rx,Ry))
imgs=np.array(imgs); meta=np.array(meta); tree=cKDTree(imgs)
print("tree built",flush=True)
fH=h5py.File(f"{D}/hamiltonians_pred.h5","r"); fS=h5py.File(f"{D}/overlaps.h5","r")
eps_pz=np.mean([np.real(fH[f"[0, 0, 0, {i}, {i}]"][PZ,PZ]) for i in range(1,50)])
print(f"eps_pz={eps_pz:.4f}",flush=True)
t0=time.time(); rows=[]; rng=np.random.default_rng(0); nlk=0
for src in (0,1):
    idxs=np.where(layer==src)[0]; samp=rng.choice(idxs,size=min(50,len(idxs)),replace=False)
    for ci,i in enumerate(samp):
        for n in tree.query_ball_point(xyz[i,:2],5.0):
            j,Rx,Ry=meta[n]
            if abs(int(layer[j])-int(layer[i]))!=1: continue
            key=f"[{Rx}, {Ry}, 0, {i+1}, {j+1}]"; nlk+=1
            try: H=float(np.real(fH[key][PZ,PZ])); S=float(np.real(fS[key][PZ,PZ]))
            except KeyError: continue
            dxy=np.linalg.norm(xyz[i,:2]-imgs[n])
            rows.append((min(int(layer[i]),int(layer[j])),dxy,H,S))
        if ci%10==0: print(f"  src{src} {ci}/{len(samp)} lookups={nlk} collected={len(rows)} {time.time()-t0:.0f}s",flush=True)
fH.close(); fS.close()
rows=np.array(rows); np.savez("/tmp/HS_inter.npz",rows=rows,eps_pz=eps_pz)
print(f"DONE {len(rows)} {time.time()-t0:.0f}s",flush=True)
for pair,nm in [(0,"L0-L1"),(1,"L1-L2")]:
    r=rows[rows[:,0]==pair]
    if not len(r):continue
    print(f"\n{nm}: n={len(r)}  |H|max={np.abs(r[:,2]).max()*1000:.0f}meV",flush=True)
    for dlo in np.arange(3.0,4.75,0.25):
        m=(r[:,1]>=dlo)&(r[:,1]<dlo+0.25)
        if m.sum()>=2:
            H=r[m,2].mean()*1000; S=r[m,3].mean(); ES=eps_pz*S*1000
            print(f"  dxy{dlo:.2f}: H={H:+7.1f} S={S:+.5f} -E_D*S={-ES:+7.1f} t_eff={H-ES:+7.1f}meV n={m.sum()}",flush=True)

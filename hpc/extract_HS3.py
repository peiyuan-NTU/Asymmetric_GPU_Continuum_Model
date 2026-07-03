import numpy as np, h5py, time
from scipy.spatial import cKDTree
D="/home/peiyuan/poscar_batch/TTG_8_25/diag"
sp=np.loadtxt(f"{D}/site_positions.dat"); sp=sp if sp.shape[0]==3 else sp.T; xyz=sp.T
z=xyz[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); layer=np.digitize(z,bnds)
lat=np.loadtxt(f"{D}/lat.dat"); A=lat[:2,:2]; PZ=4
# build image table of ALL atoms in R in {-1,0,1}^2 (xy)
imgs=[]; meta=[]
for Rx in(-1,0,1):
  for Ry in(-1,0,1):
    sh=Rx*A[0]+Ry*A[1]
    for jj in range(len(xyz)):
        imgs.append(xyz[jj,:2]+sh); meta.append((jj,Rx,Ry))
imgs=np.array(imgs); meta=np.array(meta); tree=cKDTree(imgs)
fH=h5py.File(f"{D}/hamiltonians_pred.h5","r"); fS=h5py.File(f"{D}/overlaps.h5","r")
eps_pz=np.mean([np.real(fH[f"[0, 0, 0, {i}, {i}]"][PZ,PZ]) for i in range(1,50)])
print(f"eps_pz(E_D)={eps_pz:.4f}",flush=True)
t0=time.time(); rows=[]; miss=0
rng=np.random.default_rng(0)
for src in (0,1):                                    # sample atoms in layer 0 and layer 1
    idxs=np.where(layer==src)[0]; samp=rng.choice(idxs,size=min(150,len(idxs)),replace=False)
    for i in samp:
        nb=tree.query_ball_point(xyz[i,:2],5.0)
        for n in nb:
            j,Rx,Ry=meta[n]
            if layer[j]==layer[i] or abs(int(layer[j])-int(layer[i]))!=1: continue
            dxy=np.linalg.norm(xyz[i,:2]-imgs[n]); dz=abs(xyz[i,2]-xyz[j,2]); d=np.hypot(dxy,dz)
            key=f"[{Rx}, {Ry}, 0, {i+1}, {j+1}]"
            if key in fH:
                H=float(np.real(fH[key][PZ,PZ])); S=float(np.real(fS[key][PZ,PZ])) if key in fS else 0.0
                rows.append((min(int(layer[i]),int(layer[j])),dxy,d,H,S))
            else: miss+=1
fH.close(); fS.close()
rows=np.array(rows); np.savez("/tmp/HS_inter.npz",rows=rows,eps_pz=eps_pz)
print(f"DONE {len(rows)} entries (miss {miss}) {time.time()-t0:.0f}s",flush=True)
for pair,nm in [(0,"L0-L1(2.594deg)"),(1,"L1-L2(3.89deg)")]:
    r=rows[rows[:,0]==pair]
    if not len(r):continue
    print(f"\n{nm}: n={len(r)}")
    for dlo in np.arange(3.0,5.0,0.25):
        m=(r[:,1]>=dlo)&(r[:,1]<dlo+0.25)
        if m.sum()>=3:
            H=r[m,3].mean()*1000; S=r[m,4].mean(); ES=eps_pz*S*1000
            print(f"  dxy {dlo:.2f}: <H>={H:+7.1f}  <S>={S:+.5f}  -E_D*S={-ES:+7.1f}  t_eff={H-ES:+7.1f} meV (n={m.sum()})")

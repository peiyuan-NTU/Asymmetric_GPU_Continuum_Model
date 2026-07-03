import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import polar
D="/home/peiyuan/poscar_batch/TTG_8_25/diag"
sp=np.loadtxt(f"{D}/site_positions.dat"); sp=sp if sp.shape[0]==3 else sp.T; xyz=sp.T
z=xyz[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); layer=np.digitize(z,bnds)
lat=np.loadtxt(f"{D}/lat.dat"); A1,A2=lat[0,:2],lat[1,:2]
print("layers:",[int((layer==l).sum()) for l in (0,1,2)],"  z=",[round(xyz[layer==l][:,2].mean(),2) for l in (0,1,2)])
def lattice_mat(L):
    sub=xyz[layer==L][:,:2]
    imgs=np.vstack([sub+i*A1+j*A2 for i in(-1,0,1) for j in(-1,0,1)])
    tree=cKDTree(imgs); disps=[]
    for p in sub:                              # ALL atoms
        d,idx=tree.query(p,k=8)
        for dd,ii in zip(d[1:],idx[1:]):
            if 2.2<dd<2.7: disps.append(imgs[ii]-p)
    disps=np.array(disps); ang=np.arctan2(disps[:,1],disps[:,0])
    off=np.angle(np.mean(np.exp(1j*6*ang)))/6.0
    def binvec(target):
        sel=np.abs(((ang-target+np.pi)%(2*np.pi))-np.pi)<np.radians(12)
        v=disps[sel]; return v.mean(0),v.std(0).mean(),sel.sum()
    a1,s1,n1=binvec(off); a2,s2,n2=binvec(off+np.radians(60))
    return np.array([a1,a2]).T, (s1+s2)/2, n1+n2   # 2x2 cols a1,a2
def decomp(F):           # F = R U ; twist=angle(R), strain=U-I
    R,U=polar(F); th=np.degrees(np.arctan2(R[1,0],R[0,0]))
    eps=U-np.eye(2); tr=np.trace(eps); dev=eps-tr/2*np.eye(2)
    return th,tr*100, np.linalg.norm(dev)*100   # twist deg, iso% , aniso%
Amat={}; 
for L,nm in [(0,"L0"),(1,"L1"),(2,"L2")]:
    A,std,n=lattice_mat(L); Amat[L]=A
    a1,a2=A[:,0],A[:,1]
    print(f"{nm}: |a1|={np.linalg.norm(a1):.4f} |a2|={np.linalg.norm(a2):.4f} ang={np.degrees(np.arccos(a1@a2/np.linalg.norm(a1)/np.linalg.norm(a2))):.3f}  (scatter {std:.3f}A, n={n})")
a0=2.46; A0=a0*np.array([[1,0.5],[0,np.sqrt(3)/2]])
print("\n-- absolute deformation vs ideal graphene a0=2.46 (frame-dependent twist) --")
for L,nm in [(0,"L0"),(1,"L1"),(2,"L2")]:
    th,iso,ani=decomp(Amat[L]@np.linalg.inv(A0)); print(f"  {nm}: twist={th:+.3f}deg  iso_strain={iso:+.3f}%  aniso_strain={ani:.3f}%")
print("\n-- RELATIVE deformation w.r.t. middle layer L1 (the physical heterostrain) --")
for L,nm in [(0,"L0-L1"),(2,"L2-L1")]:
    th,iso,ani=decomp(Amat[L]@np.linalg.inv(Amat[1])); print(f"  {nm}: twist={th:+.3f}deg  iso_strain={iso:+.3f}%  aniso_strain={ani:.3f}%")

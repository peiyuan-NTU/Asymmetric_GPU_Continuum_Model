import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import polar
D="/home/peiyuan/poscar_batch/TTG_8_25/diag"
sp=np.loadtxt(f"{D}/site_positions.dat"); sp=sp if sp.shape[0]==3 else sp.T; xyz=sp.T
z=xyz[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); layer=np.digitize(z,bnds)
lat=np.loadtxt(f"{D}/lat.dat"); A1,A2=lat[0,:2],lat[1,:2]
def lattice_mat(L):
    sub=xyz[layer==L][:,:2]
    imgs=np.vstack([sub+i*A1+j*A2 for i in(-1,0,1) for j in(-1,0,1)])
    tree=cKDTree(imgs); disps=[]
    for p in sub:
        d,idx=tree.query(p,k=8)
        for dd,ii in zip(d[1:],idx[1:]):
            if 2.2<dd<2.7: disps.append(imgs[ii]-p)
    disps=np.array(disps); ang=np.arctan2(disps[:,1],disps[:,0])
    off=np.angle(np.mean(np.exp(1j*6*ang)))/6.0
    def bv(t):
        sel=np.abs(((ang-t+np.pi)%(2*np.pi))-np.pi)<np.radians(12); return disps[sel].mean(0)
    return np.array([bv(off),bv(off+np.radians(60))]).T   # 2x2 cols a1,a2 (lab frame)
a0=2.46; A0=a0*np.array([[1,0.5],[0,np.sqrt(3)/2]])       # ideal graphene, a1 along lab-x
eps={}; th={}
for L,nm in [(0,"L0"),(1,"L1"),(2,"L2")]:
    A=lattice_mat(L); F=A@np.linalg.inv(A0); R,U=polar(F)   # F=R U (right polar): U lab-frame strain
    e=U-np.eye(2); eps[nm]=e; th[nm]=np.degrees(np.arctan2(R[1,0],R[0,0]))
    print(f"{nm}: theta={th[nm]:+.3f}deg  eps=[[{e[0,0]*100:+.3f},{e[0,1]*100:+.3f}],[{e[1,0]*100:+.3f},{e[1,1]*100:+.3f}]]%  tr={np.trace(e)*100:+.3f}%  (exx-eyy={ (e[0,0]-e[1,1])*100:+.3f}, exy={e[0,1]*100:+.3f})")
np.savez("/tmp/eps_l.npz",eL0=eps["L0"],eL1=eps["L1"],eL2=eps["L2"],th=np.array([th["L0"],th["L1"],th["L2"]]))
print("saved /tmp/eps_l.npz")
# gauge field per layer (Bi-Yuan-Fu beta=3.14, a=2.46), single valley +
beta=3.14
for nm in ("L0","L1","L2"):
    e=eps[nm]; A=(np.sqrt(3)/2/a0)*beta*np.array([e[0,0]-e[1,1], -2*e[0,1]])
    print(f"  gauge A_{nm} = ({A[0]:+.5f},{A[1]:+.5f}) 1/A   |A|={np.linalg.norm(A):.5f}")

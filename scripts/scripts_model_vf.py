import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, dirac_matrix
H=27.211386245988
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band")
Z=np.load("/tmp/realK_fix.npz"); K=[Z["K0"],Z["K1"],Z["K2"]]; b1s,b2s=Z["b1s"],Z["b2s"]
kc=ks[:,0][:,None]*b1s[None,:]+ks[:,1][:,None]*b2s[None,:]
s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(kc,axis=0),axis=1))])
iK=99
print("building geometry (once)...")
m=TTLGModel([0,0,0],basis="g",n_shells=10,K_real=K)
NB=20
def mvals(qq):
    return np.sort(eigsh((m.W_aa+m.W_ab+m.D).tocsc() if False else None,k=NB,sigma=0,which="LM",return_eigenvectors=False))  # placeholder
def Hk(vfc,w,qq):
    return (w*m.M_aa+w*m.M_ab+vfc*dirac_matrix(m.pos,m.prefac,qq)).tocsc()
def model_slope(vfc,w,i0,direction,win=6):
    idxs=[i0+direction*j for j in range(win)]
    E0v=None; ys=[]; ss=[]; prev=None
    for j,i in enumerate(idxs):
        v=np.sort(eigsh(Hk(vfc,w,kc[i]),k=NB,sigma=0,which="LM",return_eigenvectors=False).real)
        if j==0:
            E0=v[np.argmin(np.abs(v))]; prev_u=E0; prev_l=E0; yu=[E0]; yl=[E0]
        else:
            cu=v[v-E0>=-2e-4]; cl=v[v-E0<=2e-4]
            pu=cu[np.argmin(np.abs(cu-prev_u))] if len(cu) else prev_u
            pl=cl[np.argmin(np.abs(cl-prev_l))] if len(cl) else prev_l
            yu.append(pu); yl.append(pl); prev_u=pu; prev_l=pl
        ss.append(abs(s[i]-s[i0]))
    su=np.polyfit(ss,yu,1)[0]; sl=np.polyfit(ss,yl,1)[0]
    return (abs(su)+abs(sl))/2
print(" scanning (vfc,w) -> model cone hbar vF (target: Gamma 4.05, K 2.43):")
print(f"{'vfc':>5}{'w':>7}{'vG':>8}{'vK':>8}  err")
best=None
for vfc in (0.6,0.7,0.8,0.9,1.0):
    for w in (0.08,0.11,0.13,0.15):
        vG=(model_slope(vfc,w,0,+1)+model_slope(vfc,w,149,-1))/2
        vK=(model_slope(vfc,w,iK,+1)+model_slope(vfc,w,iK,-1))/2
        err=abs(vG-4.05)+abs(vK-2.43)
        print(f"{vfc:5.2f}{w:7.3f}{vG:8.3f}{vK:8.3f}  {err:.3f}")
        if best is None or err<best[0]: best=(err,vfc,w,vG,vK)
print("BEST:",best)

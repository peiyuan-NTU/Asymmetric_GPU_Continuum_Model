import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
from ttlg_continuum import TTLGModel, dirac_matrix
H=27.211386245988; tag="TTG_8_25"; WIN=0.12; NB=30
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band"); Eml=(Es-chem)*H
Z=np.load("/tmp/realK_fix.npz"); K=[Z["K0"],Z["K1"],Z["K2"]]; b1s,b2s=Z["b1s"],Z["b2s"]; B=np.array([b1s,b2s])
m=TTLGModel([0,0,0],basis="g",n_shells=10,K_real=K); N=m.N
Vmat=coo_matrix((np.repeat((m.lay==2).astype(float),2),(np.arange(2*N),np.arange(2*N))),shape=(2*N,2*N)).tocsr()
sel=list(range(0,Eml.shape[0],6)); D0=[dirac_matrix(m.pos,m.prefac,ks[k,:2]@B) for k in sel]
mlw=[Eml[k][np.abs(Eml[k])<WIN] for k in sel]
def nn(a,b): b=np.sort(b); idx=np.clip(np.searchsorted(b,a),1,len(b)-1); return np.minimum(np.abs(a-b[idx]),np.abs(a-b[idx-1]))
ncall=[0]
def obj(x):
    vfc,w,Vm=x; tot=cnt=0
    for d0,ml in zip(D0,mlw):
        e=eigsh((w*m.M_aa+w*m.M_ab+vfc*d0+(Vm/1000.)*Vmat).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real
        co=e[np.abs(e)<WIN]
        if len(ml)==0 or len(co)==0: continue
        tot+=np.sum(nn(ml,co)**2)+np.sum(nn(co,ml)**2); cnt+=len(ml)+len(co)
    r=1000*np.sqrt(tot/max(cnt,1)); ncall[0]+=1
    if ncall[0]%8==0: print(f"  eval{ncall[0]} vfc={x[0]:.3f} w={x[1]:.3f} Vmid={x[2]:.1f} RMS={r:.1f}",flush=True)
    return r
print("fitting (vfc,w,Vmid)...")
r0=obj([0.78,0.11,0])
o=minimize(obj,[0.7,0.11,0],method="Nelder-Mead",bounds=[(0.2,1.2),(0.05,0.25),(-80,40)],options=dict(xatol=1e-2,fatol=0.2,maxiter=80))
print(f"\nBEST vfc={o.x[0]:.3f} w={o.x[1]:.3f} Vmid={o.x[2]:.1f}  RMS {r0:.1f}->{o.fun:.1f} meV")
np.savez("/tmp/clean_fit.npz",x=o.x)

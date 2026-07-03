import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
from multiprocessing import Pool
from ttlg_continuum import TTLGModel, dirac_matrix
H=27.211386245988; WIN=0.07; NB=40; NCORE=64
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("openmx.Band"); Eml=(Es-chem)*H
G=np.load("correct_geom.npz"); K=[G["K0"],G["K1"],G["K2"]]
Bml=np.load("realK.npz"); Bm=np.array([Bml["b1s"],Bml["b2s"]])
m=TTLGModel([0,0,0],basis="g",n_shells=12,K_real=K); N=m.N; lay=np.array(m.lay)
sel=list(range(0,Eml.shape[0],2)); qc=[ks[k,:2]@Bm for k in sel]; mlw=[Eml[k][np.abs(Eml[k])<WIN] for k in sel]
def nn(a,b): b=np.sort(b); idx=np.clip(np.searchsorted(b,a),1,len(b)-1); return np.minimum(np.abs(a-b[idx]),np.abs(a-b[idx-1]))
def worker(args):
    idx,vfo,vf1,w,V0,V1,V2=args
    pf=m.prefac*np.array([vfo,vf1,vfo])[lay-1]  # L0=L2=vfo (outer), L1=vf1 (mid)                 # per-layer vfc baked into Dirac prefac
    dv=np.repeat(np.array([V0/1000,V1/1000,V2/1000])[lay-1],2)
    Vd=coo_matrix((dv,(np.arange(2*N),np.arange(2*N))),shape=(2*N,2*N)).tocsr()
    e=eigsh((w*m.M_aa+w*m.M_ab+dirac_matrix(m.pos,pf,qc[idx])+Vd).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real
    co=e[np.abs(e)<WIN]; ml=mlw[idx]
    if len(ml)==0 or len(co)==0: return (0.0,0)
    return (float(np.sum(nn(ml,co)**2)+np.sum(nn(co,ml)**2)), len(ml)+len(co))
pool=Pool(NCORE); nc=[0]; t0=time.time()
def obj(x):
    res=pool.map(worker,[(i,*x) for i in range(len(sel))])
    tot=sum(r[0] for r in res); cnt=sum(r[1] for r in res); r=1000*np.sqrt(tot/max(cnt,1)); nc[0]+=1
    if nc[0]%15==0: print(f" eval{nc[0]} vfo={x[0]:.3f} vf1={x[1]:.3f} w={x[2]:.3f} V=[{x[3]:.0f},{x[4]:.0f},{x[5]:.0f}] RMS={r:.2f}",flush=True)
    return r
if __name__=="__main__":
    x0=[0.85,0.62,0.13,-3.1,-58.0,-0.7]
    print(f"a012 L0=L2 constrained fit (w bound raised). start RMS:",round(obj(x0),2),flush=True)
    o=minimize(obj,x0,method="Nelder-Mead",bounds=[(0.3,1.2),(0.3,1.2),(0.06,0.25),(-15,5),(-78,-45),(-12,5)],options=dict(xatol=0.02,fatol=0.05,maxiter=400))
    print(f"\nBEST vfc_outer(L0=L2)={o.x[0]:.3f} vfc_mid(L1)={o.x[1]:.3f} w={o.x[2]:.3f} V=[{o.x[3]:.1f},{o.x[4]:.1f},{o.x[5]:.1f}] RMS={o.fun:.3f}")
    print(f"  (single-vfc best was 0.507, RMS 10.73)")
    np.savez("fit_result3.npz",x=o.x,rms=o.fun); pool.close()

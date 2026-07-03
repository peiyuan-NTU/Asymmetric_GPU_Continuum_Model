import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
from ttlg_continuum import TTLGModel, true_theta_list
H=27.211386245988; WIN=0.07; NB=40
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band")
Eml=(Es-chem)*H
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; B=np.array([b1s,b2s])
EE=np.load("/tmp/eps_l.npz"); eps=[EE["eL0"],EE["eL1"],EE["eL2"]]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=12,super_b=(b1s,b2s),strain_eps=eps)
sel=list(range(0,Eml.shape[0],8))
qs=[ks[k,:2]@B for k in sel]; mlw=[Eml[k][np.abs(Eml[k])<WIN] for k in sel]
def nn(a,b): b=np.sort(b); idx=np.clip(np.searchsorted(b,a),1,len(b)-1); return np.minimum(np.abs(a-b[idx]),np.abs(a-b[idx-1]))
nc=[0]
def obj(x):
    vfc,w,V0,V1,V2=x; Von=[V0/1000,V1/1000,V2/1000]; tot=cnt=0
    for q,ml in zip(qs,mlw):
        e=eigsh(m.H_strain(q,w,w,vfc,g_scalar=0,gauge=False,vel=True,V_onsite=Von),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real
        co=e[np.abs(e)<WIN]
        if len(ml)==0 or len(co)==0: continue
        tot+=np.sum(nn(ml,co)**2)+np.sum(nn(co,ml)**2); cnt+=len(ml)+len(co)
    r=1000*np.sqrt(tot/max(cnt,1)); nc[0]+=1
    if nc[0]%10==0: print(f" eval{nc[0]} vfc={vfc:.3f} w={w:.3f} V=[{V0:.1f},{V1:.1f},{V2:.1f}] RMS={r:.2f}",flush=True)
    return r
x0=[0.80,0.11,-3.1,-61.0,-0.7]   # vfc,w(eV),V_L0,V_L1,V_L2 (meV) start at ML cone energies
print("start RMS:",round(obj(x0),2))
o=minimize(obj,x0,method="Nelder-Mead",bounds=[(0.4,1.1),(0.06,0.16),(-15,5),(-75,-45),(-12,5)],
           options=dict(xatol=0.05,fatol=0.1,maxiter=120))
print(f"\nBEST vfc={o.x[0]:.3f} w={o.x[1]:.3f} V_onsite=[{o.x[2]:.1f},{o.x[3]:.1f},{o.x[4]:.1f}]meV RMS={o.fun:.2f}")
np.savez("/tmp/full_fit.npz",x=o.x)

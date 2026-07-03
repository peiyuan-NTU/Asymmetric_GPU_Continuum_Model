import numpy as np, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
from ttlg_continuum import TTLGModel, dirac_matrix, true_theta_list
H=27.211386245988; WIN=0.12; NB=30
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band"); Eml=(Es-chem)*H; xml=np.linspace(0,1,Eml.shape[0])
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; B=np.array([b1s,b2s])
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=12,super_b=(b1s,b2s))
print("Hdim",2*m.N)
sel=list(range(0,Eml.shape[0],6)); D0=[dirac_matrix(m.pos,m.prefac,ks[k,:2]@B) for k in sel]
mlw=[Eml[k][np.abs(Eml[k])<WIN] for k in sel]
def nn(a,b): b=np.sort(b); idx=np.clip(np.searchsorted(b,a),1,len(b)-1); return np.minimum(np.abs(a-b[idx]),np.abs(a-b[idx-1]))
def obj(x):
    vfc,w=x; tot=cnt=0
    for d0,ml in zip(D0,mlw):
        e=eigsh((w*m.M_aa+w*m.M_ab+vfc*d0).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real
        co=e[np.abs(e)<WIN]
        if len(ml)==0 or len(co)==0: continue
        tot+=np.sum(nn(ml,co)**2)+np.sum(nn(co,ml)**2); cnt+=len(ml)+len(co)
    return 1000*np.sqrt(tot/max(cnt,1))
if len(sys.argv)>2: vfc,w=float(sys.argv[1]),float(sys.argv[2]); print("using given",vfc,w)
else:
    r0=obj([0.7,0.11]); o=minimize(obj,[0.7,0.11],method="Nelder-Mead",bounds=[(0.2,1.2),(0.05,0.25)],options=dict(xatol=1e-2,fatol=0.2,maxiter=60))
    vfc,w=o.x; print(f"BEST vfc={vfc:.3f} w={w:.3f}  RMS {r0:.1f}->{o.fun:.1f} meV")
# overlay
pt=np.array([[0,0],b1s/2,(2*b1s+b2s)/3,[0,0]]); samp=np.linspace(0,1,51)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None,:]]); xb=np.linspace(0,1,len(q)); vals=np.zeros((len(q),24))
for a,qq in enumerate(q): vals[a]=np.sort(eigsh((w*m.M_aa+w*m.M_ab+vfc*dirac_matrix(m.pos,m.prefac,qq)).tocsc(),k=24,sigma=4e-3,which="LM",return_eigenvectors=False).real)
fig,ax=plt.subplots(1,2,figsize=(13,6))
for a,yl in [(ax[0],0.16),(ax[1],0.05)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=15,c="0.6",alpha=.45,edgecolors="none")
    a.scatter(np.repeat(xb,24),vals.flatten(),s=6,c="tab:red",alpha=.78,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl)
ax[0].set_title(f"SUPER explicit  vfc={vfc:.3f} w={w:.3f}");plt.tight_layout();plt.savefig("/tmp/fit_super.png",dpi=140);print("wrote")
np.savez("/tmp/fit_super.npz",vfc=vfc,w=w)

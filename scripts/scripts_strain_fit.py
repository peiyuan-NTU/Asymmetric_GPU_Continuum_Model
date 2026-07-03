import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, dirac_matrix
H=27.211386245988; vfc,w,g=0.80,0.11,-0.9
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band")
Eml=(Es-chem)*H; xml=np.linspace(0,1,Eml.shape[0])
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
EE=np.load("/tmp/eps_l.npz"); eps=[EE["eL0"],EE["eL1"],EE["eL2"]]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=12,super_b=(b1s,b2s),strain_eps=eps)
m.eps_trace=m.eps_trace-m.eps_trace.mean()
pt=np.array([[0,0],b1s/2,Ksc,[0,0]]);samp=np.linspace(0,1,76)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None]]);xb=np.linspace(0,1,len(q));NB=24
def bands(strain):
    V=np.zeros((len(q),NB))
    for i,qq in enumerate(q):
        Hk=m.H_strain(qq,w,w,vfc,g_scalar=g,gauge=False,vel=True) if strain else m.H(qq,w,w,vfc)
        V[i]=np.sort(eigsh(Hk,k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real)
    return V
print("plain super...",flush=True); V0=bands(False)
print("strain-aware...",flush=True); V1=bands(True)
# Chamfer (symmetric, +-0.06 window) vs ML, sampling ML at matching x
def chamfer(V):
    tot=cnt=0
    for k in range(0,Eml.shape[0],3):
        ml=Eml[k][np.abs(Eml[k])<0.06]; xi=np.argmin(np.abs(xb-xml[k])); co=V[xi][np.abs(V[xi])<0.06]
        if len(ml)==0 or len(co)==0: continue
        def nn(a,b): b=np.sort(b); idx=np.clip(np.searchsorted(b,a),1,len(b)-1); return np.minimum(np.abs(a-b[idx]),np.abs(a-b[idx-1]))
        tot+=np.sum(nn(ml,co)**2)+np.sum(nn(co,ml)**2); cnt+=len(ml)+len(co)
    return 1000*np.sqrt(tot/max(cnt,1))
print(f"Chamfer (±60meV): plain super = {chamfer(V0):.1f} meV   strain-aware = {chamfer(V1):.1f} meV")
fig,ax=plt.subplots(1,2,figsize=(14,6))
for a,yl in [(ax[0],0.15),(ax[1],0.04)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=14,c="0.6",alpha=.45,edgecolors="none")
    a.scatter(np.repeat(xb,NB),V1.flatten(),s=6,c="tab:red",alpha=.75,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl);a.set_ylabel("E-E_F (eV)")
ax[0].scatter([],[],s=20,c="0.6",label="ML/DFT");ax[0].scatter([],[],s=20,c="tab:red",label=f"strain-aware (vfc={vfc},w={w},g={g})")
ax[0].legend(fontsize=8);fig.suptitle(f"TTG_8_25: strain-aware continuum fit  (Chamfer {chamfer(V1):.0f} meV)")
plt.tight_layout();plt.savefig("/tmp/strain_fit.png",dpi=140);print("wrote")

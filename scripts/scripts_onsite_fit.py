import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list
H=27.211386245988; vfc,w=0.80,0.11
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
Von=[0.0,-0.0617,-0.0034]   # DFT pz on-site relative to L0 (L0,L1,L2)
pt=np.array([[0,0],b1s/2,Ksc,[0,0]]);samp=np.linspace(0,1,76)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None]]);xb=np.linspace(0,1,len(q));NB=28
def bands(von,g):
    V=np.zeros((len(q),NB))
    for i,qq in enumerate(q):
        V[i]=np.sort(eigsh(m.H_strain(qq,w,w,vfc,g_scalar=g,gauge=False,vel=True,V_onsite=von),k=NB,sigma=-0.02,which="LM",return_eigenvectors=False).real)
    return V
print("with DFT on-site...",flush=True); V=bands(Von,-0.9)
# align CNP: shift model so its median near-0 matches (E_F). Use no shift first.
fig,ax=plt.subplots(1,2,figsize=(14,6))
for a,yl in [(ax[0],0.08),(ax[1],0.025)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=14,c="0.6",alpha=.45,edgecolors="none")
    a.scatter(np.repeat(xb,NB),V.flatten(),s=7,c="tab:red",alpha=.75,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl);a.set_ylabel("E-E_F(eV)")
ax[0].scatter([],[],s=20,c="0.6",label="ML/DFT");ax[0].scatter([],[],s=20,c="tab:red",label="model + DFT on-site (L1 -62meV)")
ax[0].legend(fontsize=8);fig.suptitle("TTG_8_25: continuum + per-layer on-site (does the -61meV Γ band appear?)")
# print model bands at Gamma and K
iG=0; iK=np.argmin(np.abs(xb-2/3))
print("model Γ bands ±70meV:",np.round(np.sort(V[iG][np.abs(V[iG])<0.07])*1000,1))
print("model K bands ±70meV:",np.round(np.sort(V[iK][np.abs(V[iK])<0.07])*1000,1))
print("ML    Γ: [-60.9*6, -20.3*4, -0.7*4];  K: [-66,-65,-62, -3.1*2, ...]")
plt.tight_layout();plt.savefig("/tmp/onsite_fit.png",dpi=140);print("wrote")

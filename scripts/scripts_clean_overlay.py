import sys,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, dirac_matrix
H=27.211386245988; tag="TTG_8_25"
vfc=float(sys.argv[1]) if len(sys.argv)>1 else 0.5
w=float(sys.argv[2]) if len(sys.argv)>2 else 0.17
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
Eml=(Es-chem)*H;xml=np.linspace(0,1,Eml.shape[0])
Z=np.load("/tmp/realK_fix.npz"); K=[Z["K0"],Z["K1"],Z["K2"]]; b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
m=TTLGModel([0,0,0],basis="g",n_shells=10,K_real=K)
pt=np.array([[0,0],b1s/2,Ksc,[0,0]]);samp=np.linspace(0,1,81)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None,:]])
NB=24;vals=np.zeros((len(q),NB))
for a,qq in enumerate(q):
    vals[a]=np.sort(eigsh((w*m.M_aa+w*m.M_ab+vfc*dirac_matrix(m.pos,m.prefac,qq)).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real)
xb=np.linspace(0,1,len(q)); print(f"vfc={vfc} w={w}")
fig,ax=plt.subplots(1,2,figsize=(13,6))
for a,yl in [(ax[0],0.18),(ax[1],0.05)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=16,c="0.6",alpha=.45,edgecolors="none")
    a.scatter(np.repeat(xb,NB),vals.flatten(),s=5,c="tab:red",alpha=.7,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl);a.set_ylabel("E-E_F(eV)")
ax[0].scatter([],[],s=30,c="0.6",label="ML/DFT");ax[0].scatter([],[],s=18,c="tab:red",label=f"clean realK (dots) vfc={vfc} w={w}")
ax[0].legend(fontsize=8);fig.suptitle(f"{tag} CLEAN real-K, dots  w={w} vfc={vfc}")
plt.tight_layout();plt.savefig("/tmp/clean_overlay.png",dpi=140);print("wrote")

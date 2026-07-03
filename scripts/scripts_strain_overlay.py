import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list, HBAR_VF
H=27.211386245988; vfc,w=0.8,0.11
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
EE=np.load("/tmp/eps_l.npz"); eps=[EE["eL0"],EE["eL1"],EE["eL2"]]; a0=2.46; beta=3.14
A_l=[(np.sqrt(3)/2/a0)*beta*np.array([e[0,0]-e[1,1],-2*e[0,1]]) for e in eps]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=10,super_b=(b1s,b2s))
pos,lay,prefac=m.pos,np.array(m.lay),m.prefac; N=len(pos)
def sd(tar_q,vel,gauge):
    k=pos+tar_q; hAB=np.zeros(N,complex)
    for l in (1,2,3):
        msk=lay==l; kk=k[msk].copy()
        if gauge: kk=kk+A_l[l-1]
        if vel: kk=kk@(np.eye(2)+eps[l-1]).T
        hAB[msk]=-HBAR_VF*(kk[:,0]+1j*kk[:,1])*prefac[msk]
    r=np.empty(2*N,np.int64);c=np.empty(2*N,np.int64);d=np.empty(2*N,complex);idx=np.arange(N)
    r[0::2]=2*idx;c[0::2]=2*idx+1;d[0::2]=hAB;r[1::2]=2*idx+1;c[1::2]=2*idx;d[1::2]=np.conj(hAB)
    return coo_matrix((d,(r,c)),shape=(2*N,2*N),dtype=complex).tocsr()
def VS(g):
    dv=np.array([g*np.trace(eps[l-1]) for l in lay]);dd=np.repeat(dv,2)
    return coo_matrix((dd,(np.arange(2*N),np.arange(2*N))),shape=(2*N,2*N)).tocsr()
pt=np.array([[0,0],b1s/2,Ksc,[0,0]]);samp=np.linspace(0,1,61)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None]]);xb=np.linspace(0,1,len(q));NB=20
def bands(vel,gauge,g):
    V=np.zeros((len(q),NB))
    for i,qq in enumerate(q):
        V[i]=np.sort(eigsh((w*m.M_aa+w*m.M_ab+vfc*sd(qq,vel,gauge)+VS(g)).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real)
    return V
variants=[("super (no strain)",False,False,0.0,"tab:blue"),("+V_S (g=-0.3)",False,False,-0.3,"tab:green"),("+V_S+gauge",False,True,-0.3,"tab:red")]
fig,ax=plt.subplots(1,2,figsize=(14,6))
for nm,ve,ga,g,col in variants:
    print(nm,flush=True); V=bands(ve,ga,g)
    for a in ax: a.plot(xb,V,color=col,lw=0.8,alpha=.7)
    ax[0].plot([],[],color=col,label=nm)
for a,yl in [(ax[0],0.15),(ax[1],0.04)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=12,c="0.7",alpha=.4,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl)
ax[0].scatter([],[],s=20,c="0.7",label="ML");ax[0].legend(fontsize=8);fig.suptitle("strain-aware terms vs ML (TTG_8_25)")
plt.tight_layout();plt.savefig("/tmp/strain_overlay.png",dpi=140);print("wrote",flush=True)

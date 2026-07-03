import numpy as np, sys, collections, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from ttlg_continuum import dirac_matrix
H=27.211386245988; HBAR_VF=6.582
vfc=float(sys.argv[1]) if len(sys.argv)>1 else 0.7; w=float(sys.argv[2]) if len(sys.argv)>2 else 0.11; NS=int(sys.argv[3]) if len(sys.argv)>3 else 12
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band"); Eml=(Es-chem)*H; xml=np.linspace(0,1,Eml.shape[0])
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]
def rot(d): t=np.deg2rad(d);c,s=np.cos(t),np.sin(t);return np.array([[c,-s],[s,c]])
R120=rot(120); Ksc=(2*b1s+b2s)/3.0; G12=2*b1s+b2s
thetas=[np.deg2rad(-1.297),0.0,np.deg2rad(3.89)]   # L0,L1,L2
shifts=[-Ksc,np.zeros(2),np.zeros(2)]              # cone at +Ksc, Gamma, Gamma
# ---- basis on supercell reciprocal lattice ----
rcut=(NS+0.5)*np.linalg.norm(b1s); pos=[];lay=[]
for l in range(3):
    for m in range(-NS,NS+1):
        for n in range(-NS,NS+1):
            G=m*b1s+n*b2s
            if np.linalg.norm(G)<=rcut: pos.append(G+shifts[l]); lay.append(l)
pos=np.array(pos); lay=np.array(lay); N=len(pos)
prefac=np.exp(-1j*np.array([thetas[l] for l in lay]))
# ---- explicit interlayer coupling ----
q_pairs={(1,2):[G12,R120@G12,R120@R120@G12],(0,1):[-Ksc,R120@(-Ksc),R120@R120@(-Ksc)]}
ph=[0,-2*np.pi/3,2*np.pi/3]; Pab=[np.array([[0,np.exp(1j*p)],[np.exp(-1j*p),0]]) for p in ph]; I2=np.eye(2)
tol=1e-4; raa=[];caa=[];daa=[];rab=[];cab=[];dab=[]
for (l1,l2),qs in q_pairs.items():
    fr=np.nonzero(lay==l1)[0]; to=np.nonzero(lay==l2)[0]
    hsh={(round(pos[j,0]/tol),round(pos[j,1]/tol)):j for j in to}
    for i in fr:
        for s,q in enumerate(qs):
            t=pos[i]-q; j=hsh.get((round(t[0]/tol),round(t[1]/tol)))
            if j is None: continue
            ai,aj=2*i,2*j
            for r in range(2):
                for c in range(2):
                    if I2[r,c]: raa.append(ai+r);caa.append(aj+c);daa.append(I2[r,c])
                    if Pab[s][r,c]!=0: rab.append(ai+r);cab.append(aj+c);dab.append(Pab[s][r,c])
M_aa=coo_matrix((daa,(raa,caa)),shape=(2*N,2*N),dtype=complex).tocsr(); M_aa=M_aa+M_aa.getH()
M_ab=coo_matrix((dab,(rab,cab)),shape=(2*N,2*N),dtype=complex).tocsr(); M_ab=M_ab+M_ab.getH()
laycomp=np.repeat(lay,2); A=M_ab.tocoo(); cc=collections.Counter()
for a,b in zip(laycomp[A.row],laycomp[A.col]): cc[tuple(sorted((int(a),int(b))))]+=1
print(f"N/layer={int((lay==0).sum())} Hdim={2*N}  M_ab interlayer nnz:",dict(cc))
print(f"|Ksc|={np.linalg.norm(Ksc):.5f} |G12|={np.linalg.norm(G12):.5f} ratio={np.linalg.norm(G12)/np.linalg.norm(Ksc):.3f}")
# ---- path from supercell vectors ----
pt=np.array([[0,0],b1s/2,Ksc,[0,0]]); samp=np.linspace(0,1,51)[:-1][:,None]
q=np.vstack([pt[s]*(1-samp)+pt[s+1]*samp for s in range(3)]+[pt[-1][None,:]]); xb=np.linspace(0,1,len(q))
for idx,lab in [(0,'G'),(50,'M'),(100,'K')]:
    Hk=(w*M_aa+w*M_ab+vfc*dirac_matrix(pos,prefac,q[idx])).tocsc()
    val,vec=eigsh(Hk,k=8,sigma=2e-4,which="LM"); o=np.argsort(val);val,vec=val[o],vec[:,o];got=[]
    for j in range(len(val)):
        if abs(val[j])<0.008:
            wt=[(np.abs(vec[laycomp==L,j])**2).sum() for L in(0,1,2)];hi="L0" if wt[0]>.5 else "L1" if wt[1]>.5 else "L2" if wt[2]>.5 else "mix"
            got.append(f"{val[j]*1000:+.0f}={hi}")
    print(f"  {lab}: {got}")
NB=24; vals=np.zeros((len(q),NB))
for a,qq in enumerate(q): vals[a]=np.sort(eigsh((w*M_aa+w*M_ab+vfc*dirac_matrix(pos,prefac,qq)).tocsc(),k=NB,sigma=4e-3,which="LM",return_eigenvectors=False).real)
fig,ax=plt.subplots(1,2,figsize=(13,6))
for a,yl in [(ax[0],0.18),(ax[1],0.05)]:
    a.scatter(np.repeat(xml,Eml.shape[1]),Eml.flatten(),s=16,c="0.6",alpha=.45,edgecolors="none")
    a.scatter(np.repeat(xb,NB),vals.flatten(),s=6,c="tab:red",alpha=.75,edgecolors="none")
    a.axhline(0,ls="--",lw=.5,c="k");a.set_xticks([0,1/3,2/3,1]);a.set_xticklabels(["Γ","M","K","Γ"]);a.set_ylim(-yl,yl)
ax[0].set_title(f"EXPLICIT supermoire (folded pos + lattice-vector coupling)  vfc={vfc} w={w}")
plt.tight_layout();plt.savefig("/tmp/build_super.png",dpi=140);print("wrote")

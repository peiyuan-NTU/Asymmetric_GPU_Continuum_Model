import numpy as np
H=27.211386245988; tag="TTG_8_25"
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse(f"/home/peiyuan/gpu_eig/scale_results_correctK/{tag}/openmx.Band")
E=(Es-chem)*H
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]
kc=ks[:,0][:,None]*b1s[None,:]+ks[:,1][:,None]*b2s[None,:]
s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(kc,axis=0),axis=1))]); nk=len(s)
iG0,iM,iK,iGe=0,49,99,149
def track(i0,direction,win,side):
    idxs=[i0+direction*j for j in range(win) if 0<=i0+direction*j<nk]
    E0=E[i0][np.argmin(np.abs(E[i0]))]; ys=[]; ss=[]; prev=E0
    for j,i in enumerate(idxs):
        if j==0: val=E0
        else:
            e=E[i]; cc=e[(e-E0)*side>=-2e-4]
            if len(cc)==0: cc=e
            val=cc[np.argmin(np.abs(cc-prev))]
        ys.append(val); ss.append(abs(s[i]-s[i0])); prev=val
    sl=np.polyfit(ss,ys,1)[0]
    return sl,np.array(ys)
def report(i0,d,name,win=6):
    su,yu=track(i0,d,win,+1); sl,yl=track(i0,d,win,-1)
    print(f"  {name}: up {su:+.2f}  low {sl:+.2f} eV*A   E0={E[i0][np.argmin(np.abs(E[i0]))]*1000:.1f}meV")
    print(f"      up branch meV: {np.round(yu*1000,1)}")
    print(f"      lo branch meV: {np.round(yl*1000,1)}")
    return (abs(su)+abs(sl))/2
print("nk",nk,"  ML cone tracking (hbar vF eV*A):")
print(" Gamma (L1/L2 cone, folded from 3.89 TBG):")
g1=report(iG0,+1,"G->M"); g2=report(iGe,-1,"G<-K")
print(" K (L0 cone, nearly-free graphene):")
k1=report(iK,+1,"K->G"); k2=report(iK,-1,"K<-M")
bare=6.582
print(f"\n Gamma cone hbar vF = {(g1+g2)/2:.3f} eV*A  vF/vF0={(g1+g2)/2/bare:.3f}")
print(f" K     cone hbar vF = {(k1+k2)/2:.3f} eV*A  vF/vF0={(k1+k2)/2/bare:.3f}")
# theory: L1-L2 TBG renormalization
for w in (0.110,0.145):
    kth=2*1.703*np.sin(np.deg2rad(3.89)/2); a=w/(bare*kth)
    print(f" [BM theory 3.89 TBG w={w}: alpha={a:.3f}  vF*/vF=(1-3a^2)/(1+3a^2)={(1-3*a*a)/(1+3*a*a):.3f}]")

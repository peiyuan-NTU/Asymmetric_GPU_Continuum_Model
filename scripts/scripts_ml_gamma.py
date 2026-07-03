import numpy as np
H=27.211386245988
def parse(p):
    L=open(p).read().split("\n");chem=float(L[0].split()[2]);ns=int(L[2]);ii=3+ns;ks=[];Es=[]
    while ii<len(L):
        if not L[ii].strip():ii+=1;continue
        h=L[ii].split()
        if len(h)==4:ks.append([float(x) for x in h[1:]]);Es.append(np.array(L[ii+1].split(),float));ii+=2
        else:ii+=1
    return np.array(ks),np.array(Es),chem
ks,Es,chem=parse("/home/peiyuan/gpu_eig/scale_results_correctK/TTG_8_25/openmx.Band")
E=(Es-chem)*H
for idx,nm in [(0,"Γ (start)"),(49,"M"),(99,"K"),(149,"Γ (end)")]:
    bands=E[idx]; near=np.sort(bands[np.abs(bands)<0.07])*1000
    print(f"{nm:10s} bands within ±70meV: {np.round(near,1)}")

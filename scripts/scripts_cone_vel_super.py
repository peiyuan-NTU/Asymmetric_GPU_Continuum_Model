import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, dirac_matrix, true_theta_list
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=12,super_b=(b1s,b2s))
def vel(vfc,w,center,direction):
    d=direction/np.linalg.norm(direction); dks=np.array([0.0015,0.003,0.0045,0.006]); ep=[];en=[]
    for dk in dks:
        e=np.sort(eigsh((w*m.M_aa+w*m.M_ab+vfc*dirac_matrix(m.pos,m.prefac,center+dk*d)).tocsc(),k=10,sigma=1e-3,which="LM",return_eigenvectors=False).real)
        p=e[e>1e-5]; n=e[e<-1e-5]; ep.append(p.min() if len(p) else np.nan); en.append(n.max() if len(n) else np.nan)
    ep=np.array(ep);en=np.array(en)
    sp=np.polyfit(dks,ep,1)[0]; sn=np.polyfit(dks,en,1)[0]
    return (abs(sp)+abs(sn))/2
print("target: v_G=4.05  v_K=2.43  (ratio 0.60)")
print(f"{'vfc':>5}{'w':>6}{'v_G':>7}{'v_K':>7}{'ratio':>7}{'err':>7}")
best=None
for vfc in (0.4,0.5,0.6,0.7,0.8,0.9):
    for w in (0.08,0.11,0.14,0.17):
        vG=vel(vfc,w,np.zeros(2),b1s/2); vK=vel(vfc,w,Ksc,-Ksc)
        err=abs(vG-4.05)+abs(vK-2.43)
        print(f"{vfc:5.2f}{w:6.3f}{vG:7.2f}{vK:7.2f}{vK/vG:7.3f}{err:7.2f}")
        if best is None or err<best[0]: best=(err,vfc,w,vG,vK)
print("BEST:",[round(x,3) if isinstance(x,float) else round(float(x),3) for x in best])

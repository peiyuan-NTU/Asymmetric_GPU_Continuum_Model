import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
EE=np.load("/tmp/eps_l.npz"); eps=[EE["eL0"],EE["eL1"],EE["eL2"]]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=10,super_b=(b1s,b2s),strain_eps=eps)
vfc,w=0.8,0.11
def cones(Von,g):
    out={}
    for nm,q in {"G":np.zeros(2),"K":Ksc}.items():
        Hk=m.H_strain(q,w,w,vfc,g_scalar=g,gauge=False,vel=True,V_onsite=Von)
        v=np.sort(eigsh(Hk,k=8,sigma=1e-4,which="LM",return_eigenvectors=False).real)
        out[nm]=np.round(v[np.abs(v)<0.08]*1000,1)
    return out
print("ML target: Γ ~ -0.7,  K ~ -3.1 meV")
print("no on-site, no V_S:",cones(None,0))
print("DFT raw on-site [0,-62,-3.4]meV (g_S=0):",cones([0,-0.0617,-0.0034],0))
print("  -> if Γ ≪ K, the raw -62 is overlap-inflated (non-orthogonal artifact)")
# scale the middle on-site down to see what magnitude matches ML
for vmid in (-0.062,-0.02,-0.005,0.0,0.005):
    c=cones([0,vmid,-0.0034],0)
    print(f"  V_L1={vmid*1000:+.0f}meV: Γ={c['G']}  K={c['K']}")

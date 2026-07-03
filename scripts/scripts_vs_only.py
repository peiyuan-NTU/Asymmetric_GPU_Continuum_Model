import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
E=np.load("/tmp/eps_l.npz"); eps=[E["eL0"],E["eL1"],E["eL2"]]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=10,super_b=(b1s,b2s),strain_eps=eps)
m.eps_trace=m.eps_trace-m.eps_trace.mean()   # only relative (common part -> E_F)
vfc,w=0.8,0.11
def cone(Hk):
    v=np.sort(eigsh(Hk,k=6,sigma=1e-4,which="LM",return_eigenvectors=False).real); return np.round(v[np.abs(v)<0.04]*1000,1)
print("V_S only (gauge OFF, vel ON). trace_rel: L0,L1,L2 =",np.round(m.eps_trace*100,3),"%")
print("ML target: Γ~-0.7, K~-3.1 (K ~2.4meV below Γ)")
for g in (0.0,-0.5,-0.9,-1.3):
    G=cone(m.H_strain(np.zeros(2),w,w,vfc,g_scalar=g,gauge=False,vel=True))
    K=cone(m.H_strain(Ksc,w,w,vfc,g_scalar=g,gauge=False,vel=True))
    print(f"  g={g:+.1f}: Γ={G}  K={K}  -> K-Γ ≈ {np.mean(K[K<2]) - np.mean(G[np.abs(G)<3]):+.1f} meV")

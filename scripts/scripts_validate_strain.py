import numpy as np
from scipy.sparse.linalg import eigsh
from ttlg_continuum import TTLGModel, true_theta_list
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; Ksc=(2*b1s+b2s)/3
E=np.load("/tmp/eps_l.npz"); eps=[E["eL0"],E["eL1"],E["eL2"]]
m=TTLGModel(true_theta_list(8,25),basis="super",n_shells=10,super_b=(b1s,b2s),strain_eps=eps)
m0=TTLGModel(true_theta_list(8,25),basis="super",n_shells=10,super_b=(b1s,b2s))  # plain
vfc,w=0.8,0.11
def cones(Hk,sig):
    v=np.sort(eigsh(Hk,k=6,sigma=sig,which="LM",return_eigenvectors=False).real); return np.round(v[np.abs(v)<0.04]*1000,1)
print("reduction check (strain OFF) should equal plain super:")
print("  plain super  Γ:",cones(m0.H(np.zeros(2),w,w,vfc),2e-3)," K:",cones(m0.H(Ksc,w,w,vfc),2e-3))
print("  H_strain off Γ:",cones(m.H_strain(np.zeros(2),w,w,vfc,g_scalar=0,gauge=False,vel=False),2e-3)," K:",cones(m.H_strain(Ksc,w,w,vfc,g_scalar=0,gauge=False,vel=False),2e-3))
print("\nstrain ON (gauge+vel, scalar g relative-to-mean):")
m.eps_trace = m.eps_trace - m.eps_trace.mean()   # remove unobservable common shift (-> E_F)
for g in (0.0,-0.5,-0.9):
    print(f"  g={g}: Γ:",cones(m.H_strain(np.zeros(2),w,w,vfc,g_scalar=g,gauge=True,vel=True),1e-4)," K:",cones(m.H_strain(Ksc,w,w,vfc,g_scalar=g,gauge=True,vel=True),1e-4))
print("ML target: Γ ~ -0.7, K ~ -3.1 meV  (K is ~2.4 meV below Γ)")

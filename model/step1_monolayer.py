"""Step 1: monolayer graphene  H(R) -> FT -> H(k) -> Dirac cone at K.
This is the rigorous foundation: the real-space pz tight-binding Hamiltonian, its
Fourier transform, and the Dirac point K of each layer (which the moi
re construction folds)."""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

a0 = 2.47                                              # base lattice constant (generator a0)
a1 = a0*np.array([0.8660254, -0.5]); a2 = a0*np.array([0.8660254, 0.5])   # 60-deg hex
# sublattice basis A=(1/3,1/3), B=(2/3,2/3) frac  ->  delta_AB=(a1+a2)/3
t0 = -2.8                                              # pz NN hopping (eV)
NN_R = [np.array([0,0]), np.array([-1,0]), np.array([0,-1])]   # the 3 B-cells bonded to A(0,0)

# --- REAL-SPACE H(R): one 2x2 block per cell offset R (A->B entry only; h.c. added in H(k)) ---
HR = [(nR, t0) for nR in NN_R]          # H(R)[A,B] = t0 for these 3 R; everything else 0

def recip(a1, a2):
    R=np.array([[0,-1.],[1,0]]); return 2*np.pi*(R@a2)/(a1@(R@a2)), 2*np.pi*(R@a1)/(a2@(R@a1))
b1, b2 = recip(a1, a2)

def Hk(k):
    """H(k) = sum_R H(R) e^{i k.R};  2x2 (A,B)."""
    h = sum(t*np.exp(1j*k@(nR[0]*a1+nR[1]*a2)) for nR, t in HR)
    return np.array([[0, h], [np.conj(h), 0]], complex)

K  = (2*b1 + b2)/3                                     # Dirac K of this layer
Kp = (b1 + 2*b2)/3                                     # K'
M  = b1/2
print(f"a0={a0}  |b|={np.linalg.norm(b1):.4f} 1/A   K=({K[0]:.4f},{K[1]:.4f}) |K|={np.linalg.norm(K):.4f}")
print(f"H(k) eigenvalues at K  = {np.round(np.linalg.eigvalsh(Hk(K)),5)} eV   (Dirac touch -> 0)")
print(f"H(k) eigenvalues at K' = {np.round(np.linalg.eigvalsh(Hk(Kp)),5)} eV")
# Fermi velocity from the slope just off K
dk=1e-4
slopes=[ (np.linalg.eigvalsh(Hk(K+dk*d))[1]-np.linalg.eigvalsh(Hk(K+dk*d))[0])/(2*dk) for d in (np.array([1,0]),np.array([0,1])) ]
print(f"hbar vF (numeric, two dirs) = {slopes[0]:.3f}, {slopes[1]:.3f} eV*A")
acc=a0/np.sqrt(3)
print(f"hbar vF (analytic 3/2 |t0| a_cc) = {1.5*abs(t0)*acc:.3f} eV*A")
print("\nmonolayer bands at high-sym points (eV):")
for p,l in [(np.zeros(2),"G"),(M,"M"),(K,"K"),(Kp,"K'")]:
    print(f"  {l}: {np.round(np.linalg.eigvalsh(Hk(p)),3)}")

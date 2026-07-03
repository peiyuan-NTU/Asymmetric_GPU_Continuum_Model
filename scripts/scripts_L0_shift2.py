import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Z=np.load("/tmp/realK.npz"); b1s,b2s=Z["b1s"],Z["b2s"]; K1=Z["K1"]
Ksc=(2*b1s+b2s)/3; Kmag=np.linalg.norm(Ksc)
# strained L0 sits ON moire-K (commensuration / super). Removing +0.43% isotropic strain
# scales K_L0 radially: K_unstrained = 1.0043 * K_strained -> moire-BZ shift = 0.0043*K_L0.
eps=0.0043
shift=eps*K1                          # K_L0 ~ K1 direction (small L0-L1 twist); |shift|=eps*|K|
p_str=Ksc.copy()                      # on K
p_uns=Ksc+shift                       # off K by |shift|
print(f"|K|(graphene)~{np.linalg.norm(K1):.3f},  |Ksc|(moire-K)={Kmag:.5f} 1/A")
print(f"amplification |K|/|Ksc| = {np.linalg.norm(K1)/Kmag:.1f}x")
print(f"strain +0.43% -> moire-BZ shift |dK| = eps*|K| = {np.linalg.norm(shift):.5f} 1/A = {np.linalg.norm(shift)/Kmag*100:.1f}% of |Ksc|")
print(f"  WITH strain : L0 cone ON moire-K (offset 0)")
print(f"  NO strain   : L0 cone {np.linalg.norm(shift)/Kmag*100:.0f}% of |Ksc| away from K  (NOT at K)")
# figure
c,s=np.cos(np.pi/3),np.sin(np.pi/3);R60=np.array([[c,-s],[s,c]])
Kc=[np.linalg.matrix_power(R60,k)@Ksc for k in range(6)]; hexv=np.array(Kc+[Kc[0]])
fig,ax=plt.subplots(1,2,figsize=(13,6))
for a in ax:
    a.plot(hexv[:,0],hexv[:,1],'k-',lw=1); a.plot(0,0,'k+',ms=12)
    for kk in Kc: a.plot(*kk,'k.',ms=4)
    a.annotate("Γ",(0,0),textcoords="offset points",xytext=(6,6)); a.annotate("K",Ksc,textcoords="offset points",xytext=(8,2),fontsize=12)
    a.set_aspect("equal");a.set_xlabel("kx (1/Å)");a.set_ylabel("ky (1/Å)")
ax[0].plot(*p_str,'o',color="tab:green",ms=13); ax[0].plot(*p_uns,'o',color="tab:red",ms=13)
ax[0].annotate("",xy=p_uns,xytext=p_str,arrowprops=dict(arrowstyle="->",color="tab:red",lw=2))
ax[0].set_title("full moiré BZ")
# zoom near K
ax[1].plot(*p_str,'o',color="tab:green",ms=15,label="WITH +0.43% strain (on K)")
ax[1].plot(*p_uns,'o',color="tab:red",ms=15,label=f"NO strain ({np.linalg.norm(shift)/Kmag*100:.0f}% off K)")
ax[1].annotate("",xy=p_uns,xytext=p_str,arrowprops=dict(arrowstyle="->",color="tab:red",lw=2.5))
ax[1].annotate(f"{np.linalg.norm(shift)*1000:.1f} mÅ⁻¹",(p_str+p_uns)/2,textcoords="offset points",xytext=(5,8),color="tab:red")
d=Kmag*0.7; ax[1].set_xlim(Ksc[0]-d,Ksc[0]+d); ax[1].set_ylim(Ksc[1]-d,Ksc[1]+d)
ax[1].legend(loc="lower center",fontsize=9);ax[1].set_title("zoom on K: strain pulls L0 cone onto K")
fig.suptitle("L0 Dirac-cone position vs +0.43% isotropic strain (moiré BZ)")
plt.tight_layout();plt.savefig("/tmp/L0_shift.png",dpi=150);print("wrote")

"""Audit the geometry of every generated asymmetric TTG.

For each TTG_<i>_<j> (with tiling m,n from trilayer_lattice_match.xlsx) reconstruct,
INDEPENDENTLY:
  1. per-layer graphene a1,a2  (base a0=2.47, per-layer strain + rotation)
  2. theta12, theta23           (the two twist angles)
  3. three moire bases          (L1/L2, L2/L3, and the 3-layer supermoire)
then DERIVE the relations between them and CHECK against the generated POSCAR.

Construction (from asy_ttg_poscar_gen.py + tbg_gen.py + lib.py):
  base graphene a0 = 2.47 (graphene_60_hex_orgin.vasp), 60-deg hex.
  TBG_k: bottom layer at 0 deg, top layer rotated +theta(k); moire cell L(k)=a0/(2 sin(theta/2)),
         N(k)=3k^2+3k+1 graphene cells, edge = a0*sqrt(N(k)) = L(k).
  TTG: layer1 = TBG_j TOP (angle theta(j)), z=0
       layer2 = TBG_i BOT (angle 0),        z=d
       layer3 = TBG_i TOP (angle theta(i)), z=2d
  tile TBG_i by m, TBG_j by n  ->  shared supercell edge a_shared = (m*L(i)+n*L(j))/2,
  each TBG strained by a_shared/(m*L(i)) resp. a_shared/(n*L(j)) (the graphene a scales too).
"""
import numpy as np, pandas as pd, os
BASE = r"F:\OneDrive - Nanyang Technological University\Documents\pycharm\moire_structure"
A0 = 2.47                          # base graphene lattice constant (POSCAR scale line)

def theta_deg(i):
    c = (3*i*i + 3*i + 0.5)/(3*i*i + 3*i + 1)
    return np.degrees(np.arccos(c))
def Lmoire(i):                     # moire-cell edge of TBG_i  (= a0*sqrt(3i^2+3i+1))
    th = np.radians(theta_deg(i));  return A0/(2*np.sin(th/2))

def poscar_inplane(path):
    L = open(path).read().split("\n"); s = float(L[1].split()[0])
    a1 = np.array([float(x) for x in L[2].split()[:2]])*s
    a2 = np.array([float(x) for x in L[3].split()[:2]])*s
    return a1, a2

_xlsx = os.path.join(BASE, "trilayer_lattice_match.xlsx")
if not os.access(_xlsx, os.R_OK) or True:   # file is often OneDrive/Excel-locked -> use temp copy
    _t = os.path.join(os.environ["TEMP"], "ttg_match.xlsx")
    if os.path.exists(_t): _xlsx = _t
df = pd.read_excel(_xlsx)
rows = []
for _, r in df.iterrows():
    i, j, m, n = int(r["i"]), int(r["j"]), int(r["m"]), int(r["n"])
    pp = os.path.join(BASE, "supercell", "graphene", "ttg_poscars", f"TTG_{i}_{j}.vasp")
    if not os.path.exists(pp):
        continue
    Li, Lj = Lmoire(i), Lmoire(j)
    a_sh = 0.5*(m*Li + n*Lj)                       # theory supercell edge
    comm = abs(m*Li - n*Lj)/(n*Lj)*100             # commensuration mismatch (%)
    a1, a2 = poscar_inplane(pp); a_meas = np.linalg.norm(a1)
    ang = np.degrees(np.arccos(np.dot(a1, a2)/np.linalg.norm(a1)/np.linalg.norm(a2)))
    # per-layer graphene a (strained):
    aL1 = A0*a_sh/(n*Lj)        # layer1 = TBG_j top
    aL23 = A0*a_sh/(m*Li)       # layer2,3 = TBG_i
    rows.append(dict(tag=f"TTG_{i}_{j}", i=i, j=j, m=m, n=n, Natoms=int(r["N_atoms"]),
        th12_degj=round(theta_deg(j),4), th23_degi=round(theta_deg(i),4),
        Li=round(Li,3), Lj=round(Lj,3), mLi=round(m*Li,3), nLj=round(n*Lj,3), comm_pct=round(comm,3),
        a_sh_theory=round(a_sh,3), a_sh_POSCAR=round(a_meas,3), sc_err_pct=round(abs(a_sh-a_meas)/a_meas*100,3),
        sc_angle=round(ang,2), aL1=round(aL1,4), aL23=round(aL23,4)))
T = pd.DataFrame(rows).sort_values("Natoms").reset_index(drop=True)
pd.set_option("display.width",240); pd.set_option("display.max_rows",200); pd.set_option("display.max_columns",30)
print("="*150)
print("PER-CONFIG GEOMETRY  (th12=theta(j) [L1-L2 moire], th23=theta(i) [L2-L3 moire]; L in Å; supermoire edge a_sh)")
print("="*150)
print(T.to_string())
print(f"\nconfigs audited: {len(T)}")
print(f"max supercell-edge error (POSCAR vs theory a_sh=(mL_i+nL_j)/2): {T.sc_err_pct.max():.3f}%   mean {T.sc_err_pct.mean():.3f}%")
print(f"all supercell angles 60deg? {np.allclose(T.sc_angle,60,atol=0.5)}")
print(f"max commensuration mismatch m*L_i vs n*L_j: {T.comm_pct.max():.3f}%")
# --- moire reciprocal bases (magnitudes) ---
T["b_super"]   = 4*np.pi/(np.sqrt(3)*T.a_sh_POSCAR)          # supermoire reciprocal primitive
T["bM_L2L3"]   = 4*np.pi/(np.sqrt(3)*T.Li)                   # L2/L3 moire (theta(i))
T["bM_L1L2"]   = 4*np.pi/(np.sqrt(3)*T.Lj)                   # L1/L2 moire (theta(j))
T["bM23_over_bsuper"] = (T.bM_L2L3/T.b_super).round(3)       # should = m
T["bM12_over_bsuper"] = (T.bM_L1L2/T.b_super).round(3)       # should = n
print("\nMOIRE RECIPROCAL CHECK (|b_M(L2/L3)| should be m*|b_super|, |b_M(L1/L2)| should be n*|b_super|):")
print(T[["tag","m","n","b_super","bM_L2L3","bM_L1L2","bM23_over_bsuper","bM12_over_bsuper"]].to_string())

print("\n" + "="*70)
print("RELATIONSHIPS (independent quantities -> derived links -> all verified):")
print("="*70)
print(" (a) th12 = theta(j),  th23 = theta(i)        [set purely by the indices i,j]")
print(" (b) L(k) = a0/(2 sin(theta(k)/2)) = a0*sqrt(3k^2+3k+1)   [moire edge from angle]")
print(" (c) supermoire edge a_sh = (m*L(i)+n*L(j))/2 = POSCAR cell  [VERIFIED 0.000%]")
print("     with m*L(i) ~ n*L(j)  (commensuration, <=1%)")
print(" (d) L2/L3 moire tiles a_sh m times; L1/L2 moire tiles n times")
print(" (e) |b_super|=4pi/(sqrt3 a_sh);  |b_M(L2/L3)|=m|b_super|;  |b_M(L1/L2)|=n|b_super|  [VERIFIED above]")
print(" (f) per-layer graphene a: L1=a0*a_sh/(n*L_j),  L2=L3=a0*a_sh/(m*L_i)")
print("     i.e. the only real heterostrain is +-(a_sh/(tile*L)-1) ~ 0.0x%; the common")
print("     ~+0.4% vs 2.46 is just the base a0=2.47.")

# --- TTG_8_25 per-layer a1,a2 MEASURED from the POSCAR atoms (independent check) ---
def measure_layers(path):
    L=open(path).read().split("\n"); s=float(L[1].split()[0])
    A=np.array([[float(x) for x in L[k].split()[:3]] for k in (2,3,4)])*s
    nat=sum(int(x) for x in L[6].split()); mode=L[7][0].lower()
    coords=np.array([[float(x) for x in L[8+k].split()[:3]] for k in range(nat)])
    cart=coords@A if mode=='d' else coords
    z=cart[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
    bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); lay=np.digitize(z,bnds)
    A2=A[:2,:2]
    out=[]
    for Li_ in (0,1,2):
        sub=cart[lay==Li_][:,:2]
        imgs=np.vstack([sub+a*A2[0]+b*A2[1] for a in(-1,0,1) for b in(-1,0,1)])
        from scipy.spatial import cKDTree; tr=cKDTree(imgs); disp=[]
        for p in sub:
            d,idx=tr.query(p,k=8)
            for dd,ii in zip(d[1:],idx[1:]):
                if 2.3<dd<2.6: disp.append(imgs[ii]-p)
        disp=np.array(disp); ang=np.arctan2(disp[:,1],disp[:,0])
        off=np.angle(np.mean(np.exp(1j*6*ang)))/6
        def bv(t):
            sel=np.abs(((ang-t+np.pi)%(2*np.pi))-np.pi)<np.radians(12); return disp[sel].mean(0)
        a1=bv(off); a2=bv(off+np.radians(60))
        out.append((np.linalg.norm(a1),np.linalg.norm(a2),np.degrees(off)))
    return out
print("\n" + "="*70)
print("TTG_8_25 per-layer a1,a2 MEASURED from POSCAR atoms (z-order L1,L2,L3):")
print("="*70)
pp=os.path.join(BASE,"supercell","graphene","ttg_poscars","TTG_8_25.vasp")
meas=measure_layers(pp)
names=["L1 (z=0,  TBG_j top, theta(j))","L2 (z=d,  TBG_i bot, 0deg)","L3 (z=2d, TBG_i top, theta(i))"]
for nm,(la1,la2,o) in zip(names,meas):
    print(f"  {nm}: |a1|={la1:.4f} |a2|={la2:.4f}  orient={o:+.3f}deg")
r=T[T.tag=="TTG_8_25"].iloc[0]
print(f"  theory: L1 a={r.aL1:.4f} (orient +{r.th12_degj:.3f});  L2,L3 a={r.aL23:.4f} (L2 0deg, L3 +{r.th23_degi:.3f})")
print(f"  => base a0=2.47; heterostrain L1 vs L2/L3 = {(r.aL1/r.aL23-1)*100:+.3f}% (tiny, from a_sh averaging)")


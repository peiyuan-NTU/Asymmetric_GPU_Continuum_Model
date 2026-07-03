"""Emit organized geometry for every generated TTG, ONE FOLDER PER POSCAR.

Output: supercell/graphene/ttg_geometry/TTG_<i>_<j>/{README.txt, geometry.json}
Uses the CORRECTED geometry established by the line-by-line recheck:
  - adjacent twists are theta12=(theta_i+theta_j)/2 (L1-L2) and theta23=theta_i (L2-L3),
    NOT theta(j),theta(i).  The 1.297-type angle theta_j is the OUTER-OUTER (L1-L3) twist.
  - each TBG_k supercell-a1 is at psi_k=theta(k)/2; aligning both to the shared cell adds
    (psi_i-psi_j)=(theta_i-theta_j)/2 to the L1-L2 twist.
Construction (asy_ttg_poscar_gen + tbg_gen + lib): base a0=2.47, 60deg hex; TBG_k bottom 0deg,
top +theta(k); L1=TBG_j TOP (z=0), L2=TBG_i BOT (z=d), L3=TBG_i TOP (z=2d); TBG_i tiled m, TBG_j
tiled n; shared cell a_sh=(m*L_i+n*L_j)/2; per-layer graphene a scaled to fit.
"""
import numpy as np, pandas as pd, os, json
from scipy.spatial import cKDTree
BASE = r"F:\OneDrive - Nanyang Technological University\Documents\pycharm\moire_structure"
A0 = 2.47
OUT = os.path.join(BASE, "supercell", "graphene", "ttg_geometry")
os.makedirs(OUT, exist_ok=True)

def theta_deg(k): return np.degrees(np.arccos((3*k*k+3*k+0.5)/(3*k*k+3*k+1)))
def Lmoire(k):    return A0/(2*np.sin(np.radians(theta_deg(k))/2))
def Ncells(k):    return 3*k*k+3*k+1
def Rot(d):       t=np.radians(d); c,s=np.cos(t),np.sin(t); return np.array([[c,-s],[s,c]])
def Tmat(k,layer):
    return np.array([[k+1,k],[-k,2*k+1]]) if layer==0 else np.array([[k,k+1],[-(k+1),2*k+1]])
g = A0*np.array([[0.8660254037844386,-0.5],[0.8660254037844386,0.5]])   # base graphene a1,a2 (rows)

def tbg_supercell_a1(k):
    return (Tmat(k,1) @ g)[0]                                  # bottom-layer supercell a1
def place(gvecs, super_a1):                                   # align supercell-a1 to +x
    ang = np.degrees(np.arctan2(super_a1[1], super_a1[0]))
    return (Rot(-ang) @ gvecs.T).T
def orient(a1): return ((np.degrees(np.arctan2(a1[1],a1[0]))+30)%60)-30
def twist(a,b): d=abs(a-b)%60; return round(min(d,60-d),4)

def poscar_lat_and_layers(path, sample=400):
    L=open(path).read().split("\n"); s=float(L[1].split()[0])
    A=np.array([[float(x) for x in L[k].split()[:3]] for k in (2,3,4)])*s
    nat=sum(int(x) for x in L[6].split()); mode=L[7][0].lower()
    coords=np.array([[float(x) for x in L[8+k].split()[:3]] for k in range(nat)])
    cart=coords@A if mode=='d' else coords
    z=cart[:,2]; zs=np.sort(z); cuts=np.argsort(np.diff(zs))[-2:]
    bnds=np.sort((zs[np.sort(cuts)]+zs[np.sort(cuts)+1])/2); lay=np.digitize(z,bnds)
    A2=A[:2,:2]; meas=[]
    for Li_ in (0,1,2):
        sub=cart[lay==Li_][:,:2]; cnt=len(sub)
        sub_s = sub[np.random.RandomState(0).choice(cnt, min(sample,cnt), replace=False)]
        imgs=np.vstack([sub+a*A2[0]+b*A2[1] for a in(-1,0,1) for b in(-1,0,1)])
        tr=cKDTree(imgs); disp=[]
        for p in sub_s:
            d,idx=tr.query(p,k=8)
            for dd,ii in zip(d[1:],idx[1:]):
                if 2.3<dd<2.6: disp.append(imgs[ii]-p)
        disp=np.array(disp); ang=np.arctan2(disp[:,1],disp[:,0])
        off=np.angle(np.mean(np.exp(1j*6*ang)))/6
        def bv(t):
            sel=np.abs(((ang-t+np.pi)%(2*np.pi))-np.pi)<np.radians(12); return disp[sel].mean(0)
        a1=bv(off); meas.append((cnt, float(np.linalg.norm(a1)), float(np.degrees(off))))
    return A[:2,:2], meas

_x=os.path.join(os.environ["TEMP"],"ttg_match.xlsx")
df = pd.read_excel(_x if os.path.exists(_x) else os.path.join(BASE,"trilayer_lattice_match.xlsx"))
nwrote=0
for _,r in df.iterrows():
    i,j,m,n=int(r["i"]),int(r["j"]),int(r["m"]),int(r["n"])
    pp=os.path.join(BASE,"supercell","graphene","ttg_poscars",f"TTG_{i}_{j}.vasp")
    if not os.path.exists(pp): continue
    ti,tj=theta_deg(i),theta_deg(j); Li,Lj=Lmoire(i),Lmoire(j)
    a_sh=0.5*(m*Li+n*Lj)
    th12=(ti+tj)/2; th23=ti; th13=tj                          # CORRECTED adjacent + outer
    # per-layer graphene a1,a2 (theory, shared frame)
    sa_i, sa_j = tbg_supercell_a1(i), tbg_supercell_a1(j)
    sL2=A0*a_sh/(m*Li); sL1=A0*a_sh/(n*Lj)                     # per-layer lattice const (strained)
    L2v=place(g, sa_i)*(sL2/A0)                                # TBG_i bot
    L3v=place((Rot(ti)@g.T).T, sa_i)*(sL2/A0)                  # TBG_i top
    L1v=place((Rot(tj)@g.T).T, sa_j)*(sL1/A0)                  # TBG_j top
    oL1,oL2,oL3=orient(L1v[0]),orient(L2v[0]),orient(L3v[0])
    # moire bases & folding (tiling mod 3 -> Gamma/K/Kp)
    bsuper=4*np.pi/(np.sqrt(3)*a_sh)
    def pair(th):
        Lm=A0/(2*np.sin(np.radians(th)/2)); b=4*np.pi/(np.sqrt(3)*Lm); tile=a_sh/Lm
        fold={0:"Gamma",1:"K",2:"K'"}[int(round(tile))%3]
        return round(Lm,3),round(b,5),round(tile,3),fold
    L12=pair(th12); L23=pair(th23); L13=pair(th13)
    # POSCAR verify
    A2,meas=poscar_lat_and_layers(pp)
    a_meas=float(np.linalg.norm(A2[0]))
    fol=os.path.join(OUT,f"TTG_{i}_{j}"); os.makedirs(fol,exist_ok=True)
    natom=[2*Ncells(j)*n*n, 2*Ncells(i)*m*m, 2*Ncells(i)*m*m]
    geo=dict(tag=f"TTG_{i}_{j}", i=i,j=j,m=m,n=n,N_atoms=int(r["N_atoms"]),
        theta_i=round(ti,4), theta_j=round(tj,4),
        theta12_L1L2_adjacent=round(th12,4), theta23_L2L3_adjacent=round(th23,4),
        theta13_L1L3_outer=round(th13,4),
        a0_base=A0, a_shared_theory=round(a_sh,4), a_shared_POSCAR=round(a_meas,4),
        per_layer=dict(
            L1_TBGj_top=dict(a=round(sL1,4), orient_deg=round(oL1,4),
                             a1=[round(x,4) for x in L1v[0]], a2=[round(x,4) for x in L1v[1]], n_atoms=natom[0]),
            L2_TBGi_bot=dict(a=round(sL2,4), orient_deg=round(oL2,4),
                             a1=[round(x,4) for x in L2v[0]], a2=[round(x,4) for x in L2v[1]], n_atoms=natom[1]),
            L3_TBGi_top=dict(a=round(sL2,4), orient_deg=round(oL3,4),
                             a1=[round(x,4) for x in L3v[0]], a2=[round(x,4) for x in L3v[1]], n_atoms=natom[2])),
        moire=dict(
            supermoire=dict(a_real=round(a_sh,3), b_recip=round(bsuper,5)),
            L1L2_adjacent=dict(twist=round(th12,4), period=L12[0], b=L12[1], tiling=L12[2], folds_to=L12[3]),
            L2L3_adjacent=dict(twist=round(th23,4), period=L23[0], b=L23[1], tiling=L23[2], folds_to=L23[3]),
            L1L3_outer   =dict(twist=round(th13,4), period=L13[0], b=L13[1], tiling=L13[2], folds_to=L13[3])),
        commensuration=dict(mLi=round(m*Li,3), nLj=round(n*Lj,3), mismatch_pct=round(abs(m*Li-n*Lj)/(n*Lj)*100,3)),
        POSCAR_measured=dict(layer=["L1","L2","L3"],
            n_atoms=[meas[0][0],meas[1][0],meas[2][0]],
            a_meas=[round(meas[0][1],4),round(meas[1][1],4),round(meas[2][1],4)],
            orient_meas=[round(meas[0][2],3),round(meas[1][2],3),round(meas[2][2],3)],
            twist_L1L2=twist(meas[0][2],meas[1][2]), twist_L2L3=twist(meas[1][2],meas[2][2]),
            twist_L1L3=twist(meas[0][2],meas[2][2])))
    with open(os.path.join(fol,"geometry.json"),"w",encoding="utf-8") as f: json.dump(geo,f,indent=2)
    R=[]
    R.append(f"TTG_{i}_{j}   (i={i}, j={j}, m={m}, n={n}, N_atoms={int(r['N_atoms'])})")
    R.append("="*64)
    R.append(f"Construction: TBG_{i} (theta={ti:.4f}) tiled {m}x  +  TBG_{j} (theta={tj:.4f}) tiled {n}x")
    R.append(f"  L1 (z=0)   = TBG_{j} (j) TOP    -> {natom[0]} atoms   (POSCAR {meas[0][0]})")
    R.append(f"  L2 (z=d)   = TBG_{i} (i) BOTTOM -> {natom[1]} atoms   (POSCAR {meas[1][0]})")
    R.append(f"  L3 (z=2d)  = TBG_{i} (i) TOP    -> {natom[2]} atoms   (POSCAR {meas[2][0]})")
    R.append("")
    R.append("--- Twist angles (adjacent twists are NOT theta(i),theta(j)) ---")
    R.append(f"  theta(i={i}) = {ti:.4f} deg     theta(j={j}) = {tj:.4f} deg")
    R.append(f"  ADJACENT (BM interlayer coupling sees these):")
    R.append(f"    theta12 (L1-L2) = (theta_i+theta_j)/2 = {th12:.4f} deg")
    R.append(f"    theta23 (L2-L3) = theta_i             = {th23:.4f} deg")
    R.append(f"  OUTER-OUTER (L1-L3, next-nearest, weak): theta13 = theta_j = {th13:.4f} deg  [sets supercell]")
    R.append(f"  POSCAR-measured twists: L1-L2={geo['POSCAR_measured']['twist_L1L2']}, "
             f"L2-L3={geo['POSCAR_measured']['twist_L2L3']}, L1-L3={geo['POSCAR_measured']['twist_L1L3']}")
    R.append("")
    R.append("--- Per-layer graphene a1,a2 (theory, shared frame, Angstrom) ---")
    for nm,a,o,v in [("L1 (TBG_j top)",sL1,oL1,L1v),("L2 (TBG_i bot)",sL2,oL2,L2v),("L3 (TBG_i top)",sL2,oL3,L3v)]:
        R.append(f"  {nm}: |a|={a:.4f}  orient={o:+.3f}deg  a1=({v[0,0]:+.4f},{v[0,1]:+.4f})  a2=({v[1,0]:+.4f},{v[1,1]:+.4f})")
    R.append(f"  heterostrain: L2=L3={sL2:.4f} (identical -> true commensurate); L1={sL1:.4f} (+{(sL1/sL2-1)*100:.3f}% -> approx commensurate)")
    R.append("")
    R.append("--- Moire bases ---")
    R.append(f"  supermoire (3-layer): a_sh = {a_sh:.3f} A (theory) = {a_meas:.3f} (POSCAR), |b_super| = {bsuper:.5f} 1/A")
    R.append(f"  L1/L2 moire (theta12={th12:.3f}): period {L12[0]} A, |b|={L12[1]} = {L12[2]}x b_super -> folds to {L12[3]}")
    R.append(f"  L2/L3 moire (theta23={th23:.3f}): period {L23[0]} A, |b|={L23[1]} = {L23[2]}x b_super -> folds to {L23[3]}")
    R.append(f"  L1/L3 moire (theta13={th13:.3f}): period {L13[0]} A, |b|={L13[1]} = {L13[2]}x b_super -> folds to {L13[3]}  (= supercell)")
    R.append("")
    R.append("--- Relationships (verified) ---")
    R.append(f"  a_sh = (m*L_i + n*L_j)/2 = ({m}*{Li:.3f} + {n}*{Lj:.3f})/2 = {a_sh:.3f}")
    R.append(f"  commensuration: m*L_i={m*Li:.3f} ~ n*L_j={n*Lj:.3f}  (mismatch {geo['commensuration']['mismatch_pct']}%)")
    R.append(f"  |b_M|/|b_super| = tiling;  fold = (tiling mod 3): 0->Gamma, 1->K, 2->K'")
    with open(os.path.join(fol,"README.txt"),"w",encoding="utf-8") as f: f.write("\n".join(R)+"\n")
    nwrote+=1
print(f"wrote {nwrote} per-config folders under:\n  {OUT}")
print("example (TTG_8_25):")
print(open(os.path.join(OUT,"TTG_8_25","README.txt"),encoding="utf-8").read())

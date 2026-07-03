"""Where do the (rigid) monolayer Dirac points fold in the supercell BZ?
For each layer l and valley v, Dirac at v*R(theta_l)*K0. Reduce mod b_super and
compare to Γ(0,0), K(2/3,1/3), K'(1/3,2/3), M(1/2,0).
If none fold to K, then a Dirac cone at supercell-K must be relaxation/strain-induced.
"""
import sys
import numpy as np
from ttlg_continuum import layer_recip, K_point, tag_theta_list

tag, i, j = "TTG_8_25", 8, 25
fit = np.load(f"/tmp/{tag}_fit.npz"); b1s, b2s = fit["b1s"], fit["b2s"]
theta_list = tag_theta_list(i, j)
thetas = [np.deg2rad(t) for t in theta_list]

K0 = K_point(layer_recip(0.0))                 # layer-2 K (reference)
B = np.array([b1s, b2s]).T                      # columns b1s, b2s
Binv = np.linalg.inv(B)

specials = {"Γ": np.array([0, 0]), "K": np.array([2/3, 1/3]),
            "K'": np.array([1/3, 2/3]), "M": np.array([1/2, 0]),
            "M'": np.array([0, 1/2]), "M''": np.array([1/2, 1/2])}


def classify(frac):
    f = frac % 1.0
    best, bd = None, 9
    for nm, s in specials.items():
        d = np.abs((f - s + 0.5) % 1.0 - 0.5)        # periodic distance
        dd = np.hypot(*d)
        if dd < bd:
            bd, best = dd, nm
    return best, bd


print(f"{tag}: theta_list={np.round(theta_list,3)}  |b_super|={np.linalg.norm(b1s):.4f}")
print(f"{'layer':6s} {'valley':7s} {'frac (mod1)':22s} {'nearest':8s} dist")
for l in range(3):
    Kl = R = np.array([[np.cos(thetas[l]), -np.sin(thetas[l])],
                       [np.sin(thetas[l]), np.cos(thetas[l])]]) @ K0
    for v, vn in [(1, "K"), (-1, "K'")]:
        frac = Binv @ (v * Kl)
        f = frac % 1.0
        nm, d = classify(frac)
        print(f"L{l+1:<5d} {vn:7s} ({f[0]:6.3f},{f[1]:6.3f})        {nm:8s} {d:.3f}")

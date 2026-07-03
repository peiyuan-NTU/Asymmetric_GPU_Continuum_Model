"""Angle ladder + BM coupling alpha for every available TTG_i_j config.
alpha = w_AB / (hbar v_F * k_theta),  k_theta = 2|K| sin(theta23/2).
Magic-angle TBG: alpha ~ 0.586. BM is a small-angle (theta<~3 deg) theory.
"""
import numpy as np

H = 6.58       # hbar v_F, eV*Angstrom
K = 1.703      # |K|, 1/Angstrom
WAB = 0.11     # eV

def th(n):
    return np.degrees(np.arccos((3 * n * n + 3 * n + 0.5) / (3 * n * n + 3 * n + 1)))

cfg = [(2, 7), (2, 3), (2, 4), (2, 5), (2, 12), (2, 17), (2, 22), (2, 27), (2, 30),
       (3, 10), (3, 17), (3, 24), (4, 7), (4, 13), (4, 22), (5, 16), (5, 27),
       (6, 19), (7, 22), (8, 25), (12, 37)]

rows = []
for i, j in cfg:
    t23 = th(i)
    t12 = (th(i) + th(j)) / 2
    kth = 2 * K * np.sin(np.radians(t23) / 2)
    alpha = WAB / (H * kth)
    tag = "ttg27" if (i, j) == (2, 7) else f"TTG_{i}_{j}"
    rows.append((t23, t12, alpha, tag))

print("%-10s %7s %7s %8s   %s" % ("config", "th12", "th23", "alpha23", "BM regime"))
print("-" * 52)
for t23, t12, alpha, tag in sorted(rows):
    if t23 < 3.5:
        regime = "OK-ish (near BM)"
    elif t23 < 6:
        regime = "marginal"
    else:
        regime = "OUT of BM range"
    print("%-10s %7.2f %7.2f %8.3f   %s" % (tag, t12, t23, alpha, regime))
print("-" * 52)
print("magic-angle TBG alpha ~ 0.586  (here all < 0.22 -> weak/moderate coupling)")

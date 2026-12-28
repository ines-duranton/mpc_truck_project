import dataclasses
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from tsf.filters import LinearFilter, default_tuning
from tsf.model import Truck

p = Truck()
base = default_tuning("linear", p)
weights = {"identite": np.eye(3), "diag(1,100,100)": np.diag([1.0, 100.0, 100.0])}
Ns = [5, 10, 15, 20, 30, 40, 60]
os.makedirs("plots", exist_ok=True)

def accepted_angle(flt):
    lo, hi = 0.0, np.deg2rad(60)          # lo accepté, hi refusé
    for _ in range(20):                   # bissection
        mid = (lo + hi) / 2
        flt.reset()
        if flt.solve(np.array([0, 0, 0, mid]), 0.0).ok:
            lo = mid
        else:
            hi = mid
    return np.rad2deg(lo)

def draw(ax, P, dims, label, color):
    V = np.array(P.projection(dims=dims).V)
    V = V[ConvexHull(V).vertices]
    scale = [1 if d == 0 else 180 / np.pi for d in dims]   # p_y en m, angles en degrés
    ax.fill(*(V * scale).T, alpha=0.4, color=color, label=label)

# angle accepté en fonction de N
plt.figure()
for name, Q in weights.items():
    angles = []
    for N in Ns:
        flt = LinearFilter(p, 12.0, -1, tuning=dataclasses.replace(base, N=N, Q=Q))
        angles.append(accepted_angle(flt))
        print(name, N, angles[-1])
    plt.plot(Ns, angles, "o-", label=name)
plt.xlabel("N"); plt.ylabel("angle accepté (deg)"); plt.legend(); plt.grid()
plt.savefig("plots/angle_vs_N.pdf")

# projections de X et Xf (Deliverable 2.1)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for row, (name, Q) in zip(axes, weights.items()):
    lin = LinearFilter(p, 12.0, -1, tuning=dataclasses.replace(base, Q=Q)).lin
    for ax, dims, xl in zip(row, [(1, 2), (0, 2)], ["theta (deg)", "p_y (m)"]):
        draw(ax, lin.X, dims, "X", "C0")
        draw(ax, lin.Xf, dims, "Xf", "C1")
        ax.set(title=name, xlabel=xl, ylabel="phi (deg)")
        ax.legend()
fig.tight_layout()
fig.savefig("plots/sets.pdf")
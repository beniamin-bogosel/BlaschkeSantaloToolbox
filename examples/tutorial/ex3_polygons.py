"""Tutorial, example 3: parameters with linear constraints.

Convex polygons with N = 12 prescribed normals, parameters = support values
p in [0, 1]^12; convexity = 12 linear inequalities A p <= b.
F = (4 pi A / P^2, A^2 / (2 pi W)) (area A, perimeter P, polar moment of
inertia W about the centroid), vectorized over samples (polygons.F_and_jac).

    python examples/tutorial/ex3_polygons.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread (set before numpy is imported)

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bscvt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polygons                                     # noqa: E402  (user code)


class Polygons(bscvt.Problem):
    def __init__(self, N=12):
        self.n = N                                  # parameters: support values
        self.lb, self.ub = 0.0, 1.0
        self.lincon = polygons.convexity(N)         # (A, b): A p <= b, i.e. convexity
        self.box = (-0.05, 1.05, -0.05, 1.05)       # the diagram lies in (0, 1]^2
        self.name = f"(4 pi A/P^2, A^2/(2 pi W)), {N} normals"

    def F_and_jac(self, X):                         # (M, n) -> (M, 2), (M, 2, n)
        return polygons.F_and_jac(X)


if __name__ == "__main__":
    p = Polygons(12)
    bscvt.diagnose(p)
    res = bscvt.run(p, M0=20, nref=2, seed=0)
    print(res.summary())
    A, b = p.lincon
    print("largest constraint violation:", np.max(res.X @ A.T - b))
    res.save("results/tutorial/ex3_polygons")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    Y = res.Y
    ax.plot(Y[:, 0], Y[:, 1], ".", ms=3, c="tab:red", label=f"images ({len(Y)})")
    R = polygons.regular_polygons()                 # reference points
    ax.plot(*R.T, "ko", ms=4, label="regular 3- to 8-gons")
    for x, y in zip(res.X[::4], Y[::4]):             # some shapes at their images
        V = polygons.vertices(x)
        V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.05
        ax.fill(y[0] + V[:, 0], y[1] + V[:, 1], fc="none", ec="tab:blue", lw=0.6)
    ax.set_xlabel(r"$4\pi A/P^2$")
    ax.set_ylabel(r"$A^2/(2\pi W)$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/tutorial/ex3_polygons.png", dpi=150)

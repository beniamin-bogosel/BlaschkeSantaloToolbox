"""Tutorial, example 4: general convex polygons with bound constraints only.

The region between a concave roof and a convex floor over [0, 1]
(bscvt.shapes.RoofFloor): every point of the parameter box is a convex
polygon, so the problem has no linear constraints.
F = (4 pi A/P^2, A^2/(2 pi W)) as in example 3, from bscvt.geometry.

    python examples/tutorial/ex4_graphs.py [N]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread (set before numpy is imported)

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import polygons                                 # reference points only

import numpy as np

import bscvt
from bscvt import geometry
from bscvt.shapes import RoofFloor


class RoofFloorAPW(bscvt.Problem):
    def __init__(self, N=24):
        self.shape = RoofFloor(N)                   # n = 2N + 1 parameters
        self.n = self.shape.n
        self.lb, self.ub = self.shape.bounds()      # bounds only
        self.box = (-0.05, 1.05, -0.05, 1.05)
        self.name = f"(4 pi A/P^2, A^2/(2 pi W)), roof and floor, N={N}"

    def F_and_jac(self, X):                         # (M, n) -> (M, 2), (M, 2, n)
        s = self.shape
        V = s.vertices(X)
        A, gA = geometry.area(V)                    # values and vertex gradients
        S, gS = geometry.first_moment(V)
        W0, gW0 = geometry.polar_moment(V)          # about the origin
        P, dP = s.perimeter(X)                      # exact, smooth in the parameters
        with np.errstate(divide="ignore", invalid="ignore"):
            diam = np.ptp(V[..., 1], axis=1).clip(min=1.0)
            A = np.where(A > 1e-8 * diam**2, A, np.nan)     # segments: rejected
            SS = np.sum(S * S, 1)
            W = W0 - SS / A                         # about the centroid
            gW = gW0 - (2 * np.einsum("mk,mkjd->mjd", S, gS) * A[:, None, None]
                        - SS[:, None, None] * gA) / A[:, None, None] ** 2
            dA, dW = s.chain(gA), s.chain(gW)       # gradients with respect to X
            Y = np.c_[4 * np.pi * A / P**2, A**2 / (2 * np.pi * W)]
            Jx = 4 * np.pi * (dA / P[:, None] ** 2 - 2 * (A / P**3)[:, None] * dP)
            Jy = (2 * (A * W)[:, None] * dA - (A**2)[:, None] * dW) / (2 * np.pi * W[:, None] ** 2)
        return Y, np.stack([Jx, Jy], 1)

    def sample(self, M, rng=None):                  # hulls of 12 random points
        return self.shape.sample(M, rng)


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    p = RoofFloorAPW(N)
    bscvt.diagnose(p)
    res = bscvt.run(p, M0=20, nref=2, seed=0)
    print(res.summary())
    res.save(f"results/tutorial/ex4_graphs_N{N}")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    Y = res.Y
    ax.plot(Y[:, 0], Y[:, 1], ".", ms=3, c="tab:red", label=f"images ({len(Y)})")
    R = polygons.regular_polygons()                 # reference points
    ax.plot(*R.T, "ko", ms=4, label="regular 3- to 8-gons")
    for x, y in zip(res.X[::4], Y[::4]):             # some shapes at their images
        V = p.shape.vertices(x)
        V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.05
        ax.fill(y[0] + V[:, 0], y[1] + V[:, 1], fc="none", ec="tab:blue", lw=0.6)
    ax.set_xlabel(r"$4\pi A/P^2$")
    ax.set_ylabel(r"$A^2/(2\pi W)$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"results/tutorial/ex4_graphs_N{N}.png", dpi=150)

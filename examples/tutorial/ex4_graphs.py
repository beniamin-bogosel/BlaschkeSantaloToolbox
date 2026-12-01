"""Tutorial, example 4: general convex polygons with bound constraints only.

The region between a concave roof and a convex floor over [0, 1]
(graph_shapes.py): every point of the parameter box is a convex polygon, so
the problem has no linear constraints. F = (4 pi A/P^2, A^2/(2 pi W)) as in
example 3.

    python examples/tutorial/ex4_graphs.py [N]
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread (set before numpy is imported)

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

import bscvt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_shapes as gs                           # noqa: E402  (user code)
import polygons                                     # noqa: E402


class GraphShapes(bscvt.Problem):
    def __init__(self, N=24):
        self.N, self.n = N, 2 * N + 1
        self.lb, self.ub = gs.bounds(N)             # bounds only
        self.box = (-0.05, 1.05, -0.05, 1.05)
        self.name = f"(4 pi A/P^2, A^2/(2 pi W)), roof and floor, N={N}"

    def F_and_jac(self, X):
        return gs.F_and_jac(X)

    def sample(self, M, rng=None):                  # hulls of 12 random points
        rng = np.random.default_rng(rng)
        X = []
        for _ in range(M):
            Q = rng.uniform(-1, 1, (12, 2))
            X.append(gs.from_polygon(Q[ConvexHull(Q).vertices], self.N))
        return np.array(X)


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    p = GraphShapes(N)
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
        V = gs.vertices(x)
        V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.05
        ax.fill(y[0] + V[:, 0], y[1] + V[:, 1], fc="none", ec="tab:blue", lw=0.6)
    ax.set_xlabel(r"$4\pi A/P^2$")
    ax.set_ylabel(r"$A^2/(2\pi W)$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"results/tutorial/ex4_graphs_N{N}.png", dpi=150)

"""Section 5: (100 A/P^2, A^2/W) for convex sets with two axes of symmetry.

    python examples/section5.py --n 50 --M0 15 --nref 3 --method delaunay
"""
import argparse
import os

import numpy as np

import bscvt
from bscvt.plotting import plot_stages
from bscvt.problems import ConvexShapes


def plot_shapes(problem, res, path, k=12):
    """Shapes of samples on the boundary of the diagram (cf. Figure 16)."""
    import matplotlib.pyplot as plt
    idx = res.boundary_samples()
    Y = res.Y[idx]
    order = np.argsort(np.arctan2(Y[:, 1] - 3.0, Y[:, 0] - 4.0))  # around the band
    sel = idx[order[np.linspace(0, len(order) - 1, k).astype(int)]]
    fig, axs = plt.subplots(2, k // 2, figsize=(2 * k // 2, 4.4))
    for ax, i in zip(axs.ravel(), sel):
        V = problem.full_polygon(res.X[i])
        ax.fill(V[:, 0], V[:, 1], color="0.8", ec="k", lw=0.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"({res.Y[i, 0]:.2f}, {res.Y[i, 1]:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="number of shape parameters")
    ap.add_argument("--M0", type=int, default=15)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--method", choices=["spheres", "delaunay"], default="delaunay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/section5")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"apw_n{args.n}_{args.method}")

    p = ConvexShapes(args.n)
    res = bscvt.run(p, M0=args.M0, nref=args.nref, method=args.method, seed=args.seed)
    print(res.summary())
    res.save(tag)
    import matplotlib
    matplotlib.use("Agg")
    plot_stages(res, f"{tag}.png")
    plot_shapes(p, res, f"{tag}_shapes.png")


if __name__ == "__main__":
    main()

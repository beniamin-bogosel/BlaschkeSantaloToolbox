"""Hand a user function to the toolbox: the (A, P, W) diagram of convex polygons.

The user code is apw.py (no dependency on bscvt). This script is all a user
writes:

    python examples/user_apw/run.py [--m 12 --n_jobs 4]
"""
import argparse
import os
import sys

import numpy as np

import bscvt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apw import apw            # noqa: E402  (user code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=12, help="number of points (n = 2m)")
    ap.add_argument("--M0", type=int, default=20)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--method", default="spheres", choices=["spheres", "delaunay"])
    ap.add_argument("--alg2", type=int, default=500)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--out", default="results/user_apw")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"apw_m{args.m}_{args.method}")

    # 1. the user's function as a toolbox problem
    p = bscvt.UserFunction(apw, n=2 * args.m, lb=-1.0, ub=1.0,
                           box=(-0.1, 1.1, -0.1, 1.1), n_jobs=args.n_jobs,
                           name=f"(4 pi A/P^2, A^2/(2 pi W)), hull of {args.m} points")
    # 2. checks, 3. computation
    bscvt.diagnose(p)
    res = bscvt.run(p, M0=args.M0, nref=args.nref, method=args.method,
                    alg2_iters=args.alg2, seed=0)
    print(res.summary())
    print(p.summary())
    res.save(tag)
    Y = res.Y
    p.close()
    print("all images in (0, 1]^2:", bool(np.all((Y > 0) & (Y <= 1 + 1e-12))))
    b = res.boundary()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bscvt.plotting import plot_boundary, plot_diagram
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    plot_diagram(p, res.X, res.box, ax=axs[0])
    axs[1].plot(Y[:, 0], Y[:, 1], ".", c="tab:red", ms=3, label=f"hulls of {args.m} points")
    plot_boundary(b, ax=axs[1], color="tab:red", lw=0.8)
    # Section 5 (two axes of symmetry), rescaled: x = 4 pi/100 F1, y = F2/(2 pi)
    sec5 = "results/section5/apw_n50_spheres"
    if os.path.exists(sec5 + ".npz"):
        from bscvt.problems import ConvexShapes
        r5 = bscvt.Result.load(sec5, ConvexShapes(50))
        Y5 = r5.Y * [4 * np.pi / 100, 1 / (2 * np.pi)]
        axs[1].plot(Y5[:, 0], Y5[:, 1], ".", c="tab:blue", ms=1.5,
                    label="two axes of symmetry (Section 5)")
    for ax in axs:
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(r"$x = 4\pi A/P^2$")
        ax.set_ylabel(r"$y = A^2/(2\pi W)$")
    axs[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(tag + ".png", dpi=150)
    print("saved", tag + ".png")


if __name__ == "__main__":
    main()

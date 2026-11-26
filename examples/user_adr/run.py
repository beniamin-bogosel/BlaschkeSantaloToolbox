"""Hand a user function to the toolbox: the (A, D, r) diagram.

The user code is adr.py (no dependency on bscvt). This script is all a user
writes to compute the diagram:

    python examples/user_adr/run.py [--m 12 --n_jobs 4]
"""
import argparse
import os
import sys

import numpy as np

import bscvt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adr import D_STAR, adr, y_lower, y_upper      # noqa: E402  (user code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=12, help="number of points (n = 2m)")
    ap.add_argument("--M0", type=int, default=20)
    ap.add_argument("--nref", type=int, default=2)
    ap.add_argument("--method", default="delaunay", choices=["spheres", "delaunay"])
    ap.add_argument("--alg2", type=int, default=300)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--out", default="results/user_adr")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. the user's function, as a toolbox problem
    p = bscvt.UserFunction(adr, n=2 * args.m, lb=-1.0, ub=1.0,
                           box=(-0.1, 1.1, -0.1, 1.1), n_jobs=args.n_jobs,
                           name=f"(2r/D, pi r^2/A), hull of {args.m} points")
    # 2. checks before the run
    bscvt.diagnose(p)
    # 3. the computation
    res = bscvt.run(p, M0=args.M0, nref=args.nref, method=args.method,
                    alg2_iters=args.alg2, seed=0)
    print(res.summary())
    print(p.summary())
    p.close()
    res.save(os.path.join(args.out, "adr"))

    # 4. compare with the exact diagram
    Y = res.Y
    xs = Y[:, 0]
    tol = 1e-9
    inside = (Y[:, 1] <= y_upper(xs) + tol) & (Y[:, 1] >= y_lower(xs) - tol)
    print(f"images inside the exact diagram: {inside.sum()} / {len(Y)}")
    b = res.boundary()
    t = np.linspace(1e-6, 1 - 1e-9, 2000)
    exact = np.vstack([np.c_[t, y_upper(t)], np.c_[t[::-1], y_lower(t[::-1])]])
    d = bscvt.distance_to_curve(b.loops[0], exact)
    print(f"boundary: Hausdorff distance to the exact boundary {d['hausdorff']:.3g}, "
          f"mean {d['mean']:.3g} (spacing {b.spacing:.3g})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bscvt.plotting import plot_boundary, plot_diagram
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    plot_diagram(p, res.X, res.box, ax=axs[0])
    for ax in axs:
        ax.plot(t, y_upper(t), "k-", lw=1)
        ax.plot(t, y_lower(t), "k-", lw=1)
        ax.plot(t, t ** 2, "k:", lw=0.8)                 # 4A <= pi D^2
        ax.plot(t, np.pi * t / 4, "k:", lw=0.8)          # A <= 2 r D
        ax.axvline(2 / D_STAR, color="0.7", lw=0.6)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("x = 2r/D")
        ax.set_ylabel(r"y = $\pi r^2/A$")
    axs[1].plot(Y[:, 0], Y[:, 1], ".", c="tab:red", ms=3)
    plot_boundary(b, ax=axs[1], color="tab:blue")
    axs[1].set_title(f"extracted boundary (blue), exact curves (black)\n"
                     f"Hausdorff {d['hausdorff']:.3g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "adr.png"), dpi=150)
    print("saved", os.path.join(args.out, "adr.png"))


if __name__ == "__main__":
    main()

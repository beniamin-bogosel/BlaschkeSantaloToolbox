"""Close-up of the lower side of the (A, P, T) diagram for saved runs.

    python examples/user_apt/plot_lower.py [--runs apt_m12_lightning_r1 apt_m12_lightning_r2]

Needs the saved results (run.py) and the cached reference curves
(families_lightning.npz, written by run.py). No evaluation of F.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bscvt                                  # noqa: E402
from apt import apt                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["apt_m12_lightning_r1", "apt_m12_lightning_r2"])
    ap.add_argument("--dir", default="results/user_apt")
    ap.add_argument("--xlim", type=float, nargs=2, default=(0.45, 0.92))
    ap.add_argument("--ylim", type=float, nargs=2, default=(0.35, 0.92))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull
    from bscvt.plotting import plot_boundary
    st = np.load(os.path.join(args.dir, "families_lightning.npz"))["st"]
    fig, axs = plt.subplots(1, len(args.runs), figsize=(6.5 * len(args.runs), 6), squeeze=False)
    for ax, run in zip(axs[0], args.runs):
        p = bscvt.UserFunction(apt, n=24, lb=-1.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1), n_jobs=1)
        res = bscvt.Result.load(os.path.join(args.dir, run), p)
        Y = res.Y
        ax.plot(*st.T, "-", c="tab:purple", lw=1, label="stadiums")
        plot_boundary(res.boundary(), ax=ax, color="tab:red", lw=0.8)
        hb = ConvexHull(Y).vertices
        ax.plot(*Y[np.r_[hb, hb[:1]]].T, "k--", lw=0.6, label="convex hull of images")
        (x0, x1), (y0, y1) = args.xlim, args.ylim
        for i, x in enumerate(res.X):
            if not (x0 < Y[i, 0] < x1 and y0 < Y[i, 1] < y1):
                continue
            P = x.reshape(-1, 2)
            V = P[ConvexHull(P).vertices]
            V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.025
            V = np.vstack([V, V[:1]])
            ax.plot(Y[i, 0] + V[:, 0], Y[i, 1] + V[:, 1], "-", lw=0.6, c="tab:blue")
        ax.plot(Y[:, 0], Y[:, 1], ".", c="tab:red", ms=4)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(f"{run}, M = {len(Y)}")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = os.path.join(args.dir, "apt_m12_lower_zoom.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()

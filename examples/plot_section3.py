"""Figures for the Section 3 comparison (style of Figure 3 of the paper).

Run examples/section3.py first. If the reference data are available, the
paper's final configurations are shown in the top row.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from bscvt import CVTObjective, TrDet
from bscvt.reference import TABLE1, has_reference, load_paper


def draw(ax, obj, x, title):
    v = obj.info(x, cells=True)
    rng = np.random.default_rng(1)
    cols = 0.6 + 0.4 * rng.random((obj.M, 3))
    ax.add_collection(PolyCollection(v["cells"], facecolors=cols,
                                     edgecolors="0.5", linewidths=0.6))
    ax.plot(v["centroid"][:, 0], v["centroid"][:, 1], ".", c="tab:blue", ms=3)
    ax.plot(v["Y"][:, 0], v["Y"][:, 1], ".", c="tab:red", ms=4)
    x0, x1, y0, y1 = obj.box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_title(f"{title}\nE = {v['G']:.6f}", fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/section3")
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 4])
    args = ap.parse_args()
    dims, out = args.dims, args.dir
    paper = has_reference()

    nrow = 2 if paper else 1
    fig, axs = plt.subplots(nrow, len(dims), figsize=(5 * len(dims), 4.8 * nrow),
                            squeeze=False)
    for j, d in enumerate(dims):
        dat = np.load(f"{out}/d{d}_asl.npz")
        box = tuple(dat["box"])
        obj = CVTObjective(TrDet(d), int(dat["M"]), box)
        if paper:
            _, Xp, _ = load_paper(d)
            draw(axs[0, j], obj, Xp.ravel(), f"d={d}: paper, Knitro active-set")
        draw(axs[-1, j], obj, dat["x"], f"d={d}: active-set L-BFGS")
    fig.suptitle("(tr, det) diagrams  (red: images F(x_i), blue: Voronoi centroids)")
    fig.tight_layout()
    fig.savefig(f"{out}/fig3_comparison.png", dpi=130)

    fig, axs = plt.subplots(1, len(dims), figsize=(5 * len(dims), 4.2), squeeze=False)
    for j, d in enumerate(dims):
        ax = axs[0, j]
        for s, lab in (("asl", "active-set L-BFGS"), ("lbfgsb", "scipy L-BFGS-B")):
            try:
                h = np.load(f"{out}/d{d}_{s}.npz")["history"]
            except FileNotFoundError:
                continue
            ax.plot(h[:, 0], h[:, 1], label=lab)
        ax.axhline(TABLE1[d][1], c="k", ls="--", lw=1, label="paper Alg. 2 (Knitro)")
        ax.axhline(TABLE1[d][0], c="0.5", ls=":", lw=1, label="paper Alg. 1 (Lloyd)")
        ax.set_ylim(TABLE1[d][1] * 0.998, TABLE1[d][1] * 1.02)
        ax.set_xlabel("iteration")
        ax.set_ylabel("energy (2.4)")
        ax.set_title(f"d = {d}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/convergence.png", dpi=130)
    print("saved", f"{out}/fig3_comparison.png", f"{out}/convergence.png")


if __name__ == "__main__":
    main()

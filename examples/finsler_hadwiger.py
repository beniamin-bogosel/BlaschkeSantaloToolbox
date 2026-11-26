"""Finsler-Hadwiger diagram of triangles (Figure 1 of the reference).

Reference: B. Bogosel, Optimal Finsler-Hadwiger inequalities,
arXiv:2508.06285, 2025.

    X = Q/(a+b+c)^2,  Y = 12 sqrt(3) S/(a+b+c)^2,  Q = (a-b)^2+(b-c)^2+(c-a)^2.

The exact diagram is known (Theorem 2), so the quality of the samples can be
measured: all images must lie in it, and the boundary should be covered.

    python examples/finsler_hadwiger.py [--M0 20 --nref 3 --method delaunay]
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

import bscvt
from bscvt.problems import FinslerHadwiger


def boundary_fill(Y, B):
    """Largest distance from a point of the exact boundary B to the images Y."""
    return float(cKDTree(Y).query(B)[0].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M0", type=int, default=20)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--method", choices=["spheres", "delaunay"], default="delaunay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/finsler_hadwiger")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"fh_{args.method}")

    p = FinslerHadwiger()
    res = bscvt.run(p, M0=args.M0, nref=args.nref, method=args.method, seed=args.seed)
    print(res.summary())
    res.save(tag)

    B = p.exact_boundary(2000)
    rows = []
    for k, st in enumerate(res.stages):
        Y = p.F(st["X"])
        Yr = p.F(p.sample(len(Y), 100 + k))            # random samples, same number
        rows.append(dict(stage=k, M=len(Y), energy=st["energy"],
                         all_inside=bool(p.inside(Y).all()),
                         fill_cvt=boundary_fill(Y, B), fill_random=boundary_fill(Yr, B)))
        print(rows[-1])
    with open(f"{tag}_metrics.json", "w") as fh:
        json.dump(rows, fh, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bscvt.plotting import plot_diagram

    M = res.stages[-1]["M"]
    Yr = p.F(p.sample(M, 1))
    Ybig = p.F(p.sample(10 ** 6, 2))
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    Xl = np.linspace(0, 0.5, 100)
    for ax in axs:
        ax.plot(B[:, 0], B[:, 1], "k-", lw=1, label="exact boundary (Thm. 2)")
        ax.plot(Xl, 1 - 2 * Xl, "g--", lw=0.8, label="Finsler-Hadwiger")
        ax.plot(Xl[Xl <= 0.125], 1 - 8 * Xl[Xl <= 0.125], "m--", lw=0.8,
                label="reverse Finsler-Hadwiger")
    axs[0].plot(Ybig[:, 0], Ybig[:, 1], ",", c="tab:gray", alpha=0.3)
    axs[0].set_title("$10^6$ random triangles")
    axs[1].plot(Yr[:, 0], Yr[:, 1], ".", c="tab:red", ms=3)
    axs[1].set_title(f"{M} random triangles")
    plot_diagram(p, res.X, res.box, ax=axs[2],
                 title=f"{M} samples, CVT (Algorithm 3)")
    for ax in axs:
        ax.set_xlim(-0.03, 0.53)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("$X = Q/(a+b+c)^2$")
    axs[0].set_ylabel(r"$Y = 12\sqrt{3}\,S/(a+b+c)^2$")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{tag}.png", dpi=150)
    from bscvt.plotting import plot_stages
    plot_stages(res, f"{tag}_stages.png")
    print("saved", f"{tag}.png")


if __name__ == "__main__":
    main()

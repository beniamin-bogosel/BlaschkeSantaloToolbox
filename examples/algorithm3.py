"""Algorithm 3 (multi-grid) for the (tr, det) diagrams, Section 4.3 of the paper.

    python examples/algorithm3.py --d 3                    # refinement around samples
    python examples/algorithm3.py --d 2 --method delaunay  # Delaunay midpoints
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

import bscvt
from bscvt.plotting import plot_stages
from bscvt.problems import TrDet


def exact_boundary_d2(n=2000):
    """Boundary of the d = 2 diagram: |q| - 2 <= det <= q^2/4, q in [-2, 2]."""
    q = np.linspace(-2, 2, n)
    return np.vstack([np.c_[q, q ** 2 / 4], np.c_[q, np.abs(q) - 2]])


def metrics(res, stage):
    """Quality indicators of one stage."""
    v = res.info(stage)
    X = res.stages[stage]["X"]
    rel = np.linalg.norm(v["Y"] - v["centroid"], axis=1) / np.sqrt(v["area"])
    nn = cKDTree(v["Y"]).query(v["Y"], k=2)[0][:, 1]
    out = dict(M=len(X), energy=float(v["G"]),
               boundary_samples=int(np.sum(rel > 0.05)),
               median_nn_dist=float(np.median(nn)),
               samples_at_bound=int(np.sum(np.any(np.abs(X) >= 1 - 1e-9, axis=1))))
    if res.problem.d == 2:
        q, t = v["Y"][:, 0], v["Y"][:, 1]
        out["all_inside_exact"] = bool(np.all((t <= q ** 2 / 4 + 1e-9)
                                              & (t >= np.abs(q) - 2 - 1e-9)))
        out["boundary_fill_max"] = float(cKDTree(v["Y"]).query(exact_boundary_d2())[0].max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--M0", type=int, default=30)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--method", choices=["spheres", "delaunay"], default="spheres")
    ap.add_argument("--lloyd", type=int, default=50, help="q1")
    ap.add_argument("--alg2", type=int, default=1000, help="q2")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/algorithm3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"d{args.d}_{args.method}")

    res = bscvt.run(TrDet(args.d), M0=args.M0, nref=args.nref, method=args.method,
                    seed=args.seed, lloyd_iters=args.lloyd, alg2_iters=args.alg2)
    res.save(tag)
    summary = [dict(metrics(res, k), time=s["time"], alg2_nit=s["alg2_nit"],
                    refine=s["refine"]) for k, s in enumerate(res.stages)]
    with open(f"{tag}_metrics.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    for s in summary:
        print({k: v for k, v in s.items() if k != "refine"})
    import matplotlib
    matplotlib.use("Agg")
    fig = plot_stages(res, f"{tag}.png")
    if args.d == 2:
        B = exact_boundary_d2(400)
        for ax in fig.axes:
            ax.plot(B[:400, 0], B[:400, 1], "k-", lw=0.7)
            ax.plot(B[400:, 0], B[400:, 1], "k-", lw=0.7)
        fig.savefig(f"{tag}.png", dpi=150)


if __name__ == "__main__":
    main()

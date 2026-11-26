"""Algorithm 3 (multi-grid) for the (tr, det) diagrams, Section 4.3 of the paper.

    python examples/algorithm3.py --d 2 --M0 30 --nref 3 --method spheres
    python examples/algorithm3.py --d 2 --plot          # figures from saved run
"""
import argparse
import json
import os

import numpy as np

from bscvt import CVTObjective, TrDet
from bscvt.multigrid import multigrid


def exact_boundary_d2(n=2000):
    """Boundary of the (tr, det) diagram of Sym_2([-1,1]): |q|-2 <= det <= q^2/4."""
    q = np.linspace(-2, 2, n)
    return np.vstack([np.c_[q, q ** 2 / 4], np.c_[q, np.abs(q) - 2]])


def inside_d2(Y, tol=1e-9):
    q, t = Y[:, 0], Y[:, 1]
    return (np.abs(q) <= 2 + tol) & (t <= q ** 2 / 4 + tol) & (t >= np.abs(q) - 2 - tol)


def boundary_metrics(Y, B):
    """Coverage of the exact boundary curve B by the images Y."""
    from scipy.spatial import cKDTree
    dB, _ = cKDTree(Y).query(B)
    nn, _ = cKDTree(Y).query(Y, k=2)
    return dict(boundary_fill_max=float(dB.max()), boundary_fill_mean=float(dB.mean()),
                mean_nn_dist=float(nn[:, 1].mean()))


def stage_metrics(problem, X, box):
    obj = CVTObjective(problem, len(X), box)
    v = obj.info(X.ravel())
    dist = np.linalg.norm(v["Y"] - v["centroid"], axis=1)
    h = np.sqrt(v["area"].clip(0))
    out = dict(M=len(X), energy=v["G"],
               median_rel_centroid_dist=float(np.median(dist / np.maximum(h, 1e-300))),
               samples_at_bound=int(np.sum(np.any(np.abs(X) >= 1 - 1e-9, axis=1))))
    if problem.d == 2:
        out["all_inside_exact"] = bool(inside_d2(v["Y"]).all())
        out.update(boundary_metrics(v["Y"], exact_boundary_d2()))
    return out


def plot(path, d, outdir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    dat = np.load(path)
    p = TrDet(d)
    box = tuple(dat["box"])
    keys = sorted([k for k in dat.files if k.startswith("X")], key=lambda s: int(s[1:]))
    stages = [dat["init"]] + [dat[k] for k in keys]
    labels = ["initialization"] + [f"stage {k[1:]}" for k in keys]
    fig, axs = plt.subplots(1, len(stages), figsize=(4.2 * len(stages), 4.2))
    for ax, X, lab in zip(axs, stages, labels):
        obj = CVTObjective(p, len(X), box)
        v = obj.info(X.ravel(), cells=True)
        cols = 0.6 + 0.4 * np.random.default_rng(1).random((len(X), 3))
        lw = 0.6 if len(X) < 500 else 0.2
        ms = 4 if len(X) < 500 else 1.2
        ax.add_collection(PolyCollection(v["cells"], facecolors=cols,
                                         edgecolors="0.5", linewidths=lw))
        ax.plot(v["centroid"][:, 0], v["centroid"][:, 1], ".", c="tab:blue", ms=ms)
        ax.plot(v["Y"][:, 0], v["Y"][:, 1], ".", c="tab:red", ms=ms)
        if d == 2:
            B = exact_boundary_d2(400)
            ax.plot(B[:400, 0], B[:400, 1], "k-", lw=0.7)
            ax.plot(B[400:, 0], B[400:, 1], "k-", lw=0.7)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_title(f"{lab}: M = {len(X)}", fontsize=10)
    fig.tight_layout()
    out = os.path.join(outdir, f"alg3_{tag}.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--M0", type=int, default=30)
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--method", choices=["spheres", "delaunay"], default="spheres")
    ap.add_argument("--nadd", type=int, default=5)
    ap.add_argument("--lloyd", type=int, default=50, help="q1")
    ap.add_argument("--alg2", type=int, default=1000, help="q2")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/algorithm3")
    ap.add_argument("--plot", action="store_true", help="only plot a saved run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = f"d{args.d}_{args.method}"
    path = os.path.join(args.out, f"{tag}.npz")
    if args.plot:
        plot(path, args.d, args.out, tag)
        return

    p = TrDet(args.d)
    X0 = np.random.default_rng(args.seed).uniform(-1, 1, (args.M0, p.n))
    stages = multigrid(p, X0, nref=args.nref, method=args.method, nadd=args.nadd,
                       lloyd_iters=args.lloyd, alg2_iters=args.alg2)
    summary = []
    for k, s in enumerate(stages):
        m = stage_metrics(p, s["X"], p.box)
        m.update(stage=k, refine={a: b for a, b in s["refine"].items()},
                 alg2_nit=s["alg2_nit"], alg2_nfev=s["alg2_nfev"],
                 alg2_message=s["alg2_message"], time=s["time"])
        summary.append(m)
        print(json.dumps(m))
    np.savez(path, init=X0, box=np.array(p.box),
             **{f"X{k}": s["X"] for k, s in enumerate(stages)})
    with open(os.path.join(args.out, f"{tag}.json"), "w") as fh:
        json.dump(dict(args=vars(args), stages=summary), fh, indent=1)
    plot(path, args.d, args.out, tag)


if __name__ == "__main__":
    main()

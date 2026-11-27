"""A PDE-based diagram: area, perimeter and torsional rigidity of convex
polygons, the torsion being computed by FreeFEM (see apt.py, torsion.edp).

    python examples/user_apt/run.py [--m 12 --nref 1 --n_jobs 4 --solver lightning]

Coordinates x = 4 pi A/P^2, y = 8 pi T/A^2 (disk: (1, 1)). Reference curves:
Polya / Makai bounds 2x/3 <= y <= 4x/3 (convex sets), Saint-Venant y <= 1,
rectangles and regular polygons.
"""
import argparse
import functools
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process
import numpy as np                          # noqa: E402

import bscvt                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apt import apt, polygon_AP, torsion, torsion_rectangle    # noqa: E402  (user code)
import lightning_torsion                                       # noqa: E402

SOLVER = "lightning"


def xy_polygon(V):
    """(x, y) of the convex polygon V (counter-clockwise)."""
    A, P, _, _ = polygon_AP(V)
    T = (lightning_torsion.torsion if SOLVER == "lightning" else torsion)(V)[0]
    return 4 * np.pi * A / P ** 2, 8 * np.pi * T / A ** 2


def rectangles(t):
    """(x, y) of the rectangles 1 x t, t in (0, 1] (series for T)."""
    T = np.array([torsion_rectangle(1.0, s) for s in t])
    A, P = t, 2 * (1 + t)
    return 4 * np.pi * A / P ** 2, 8 * np.pi * T / A ** 2


def isosceles(heights):
    """(x, y) of the isosceles triangles with base 1 and the given heights."""
    return np.array([xy_polygon(np.array([[-0.5, 0], [0.5, 0], [0, h]])) for h in heights])


def stadiums(lengths, n=24):
    """(x, y) of stadiums (rectangle L x 2 with two half disks), the half
    disks approximated by n + 1 vertices each."""
    out = []
    for L in lengths:
        th = np.linspace(-np.pi / 2, np.pi / 2, n + 1)
        right = np.c_[L / 2 + np.cos(th), np.sin(th)]
        left = np.c_[-L / 2 - np.cos(th), -np.sin(th)]
        out.append(xy_polygon(np.vstack([right, left if L > 0 else left[1:-1]])))
    return np.array(out)


def figure(res, p, tag, m):
    Y = res.Y
    b = res.boundary()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull
    from bscvt.plotting import plot_boundary
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    s = np.linspace(0, 1, 200)
    rx, ry = rectangles(np.geomspace(1e-3, 1, 200))
    cache = os.path.join(os.path.dirname(tag), f"families_{SOLVER}.npz")
    if os.path.exists(cache):                       # the stadiums take ~3 min
        dat = np.load(cache)
        tri, st, reg = dat["tri"], dat["st"], dat["reg"]
    else:
        tri = isosceles(np.r_[np.geomspace(0.01, np.sqrt(3) / 2, 25), np.geomspace(0.9, 8, 10)])
        st = stadiums([0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 16, 40])
        reg = np.array([xy_polygon(np.c_[np.cos(th), np.sin(th)])
                        for th in (2 * np.pi * np.arange(k) / k for k in range(3, 9))])
        np.savez(cache, tri=tri, st=st, reg=reg)
    for ax in axs:
        ax.plot(s, 2 * s / 3, "k:", lw=0.8)
        ax.plot(s, np.minimum(4 * s / 3, 1), "k:", lw=0.8)
        ax.plot(rx, ry, "-", c="0.5", lw=0.8, label="rectangles")
        ax.plot(*tri.T, "-", c="tab:green", lw=0.8, label="isosceles triangles")
        ax.plot(*st.T, "-", c="tab:purple", lw=0.8, label="stadiums")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r"$x = 4\pi A/P^2$")
        ax.set_ylabel(r"$y = 8\pi T/A^2$")
    axs[0].plot(Y[:, 0], Y[:, 1], ".", c="tab:red", ms=3, label=f"hulls of {m} points")
    plot_boundary(b, ax=axs[0], color="tab:red", lw=0.8)
    for k, yk in zip(range(3, 9), reg):             # regular polygons
        axs[0].plot(*yk, "ko", ms=3)
        axs[0].annotate(str(k), yk, textcoords="offset points", xytext=(-9, 2), fontsize=7)
    axs[0].legend(fontsize=7, loc="lower right")
    axs[0].set_title(f"{SOLVER}, M = {len(Y)}; dotted: Polya/Makai and Saint-Venant bounds; "
                     "dots: regular k-gons", fontsize=8)
    # the shapes, drawn at their images
    hb = set(ConvexHull(Y).vertices)
    for i, x in enumerate(res.X):
        P = x.reshape(-1, 2)
        V = P[ConvexHull(P).vertices]
        V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.05
        V = np.vstack([V, V[:1]])
        axs[1].plot(Y[i, 0] + V[:, 0], Y[i, 1] + V[:, 1], "-", lw=0.7,
                    c="tab:red" if i in hb else "tab:blue")
    axs[1].set_title("the shapes (red: on the convex hull of the images)", fontsize=8)
    fig.tight_layout()
    fig.savefig(tag + ".png", dpi=150)
    print("saved", tag + ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=12, help="number of points (n = 2m)")
    ap.add_argument("--M0", type=int, default=20)
    ap.add_argument("--nref", type=int, default=1)
    ap.add_argument("--method", default="delaunay", choices=["spheres", "delaunay"])
    ap.add_argument("--strategy", default="auto", choices=["auto", "standard", "economical"])
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--out", default="results/user_apt")
    ap.add_argument("--solver", default="lightning", choices=["lightning", "freefem"])
    ap.add_argument("--plot_only", action="store_true", help="redraw from the saved result")
    args = ap.parse_args()
    global SOLVER
    SOLVER = args.solver
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"apt_m{args.m}_{args.solver}_r{args.nref}")

    # 1. the user's function as a toolbox problem
    p = bscvt.UserFunction(functools.partial(apt, solver=args.solver), n=2 * args.m, lb=-1.0, ub=1.0,
                           box=(-0.1, 1.1, -0.1, 1.1), n_jobs=args.n_jobs,
                           name=f"(4 pi A/P^2, 8 pi T/A^2), hull of {args.m} points, {args.solver}")
    if args.plot_only:
        res = bscvt.Result.load(tag, p)
    else:
        # 2. checks, 3. computation
        bscvt.diagnose(p)
        t0 = time.perf_counter()
        res = bscvt.run(p, M0=args.M0, nref=args.nref, method=args.method,
                        strategy=args.strategy, seed=0)
        print(res.summary())
        print(p.summary())
        print(f"wall time {time.perf_counter() - t0:.0f} s")
        res.save(tag)
        if p.failure_log:                           # keep the failed inputs for inspection
            import collections
            msgs = [str(e) for _, e in p.failure_log]
            np.savez(tag + "_failures.npz", X=np.array([x for x, _ in p.failure_log]),
                     messages=np.array(msgs))
            for m, c in collections.Counter(msg.split("\n")[0][:80] for msg in msgs).most_common():
                print(f"  failure x{c}: {m}")
    Y = res.Y
    ratio = Y[:, 1] / (2 * Y[:, 0])                 # T P^2 / A^3
    print(f"T P^2/A^3 over the samples: [{ratio.min():.4f}, {ratio.max():.4f}] "
          f"(convex sets: [1/3, 2/3])")
    figure(res, p, tag, args.m)
    p.close()


if __name__ == "__main__":
    main()

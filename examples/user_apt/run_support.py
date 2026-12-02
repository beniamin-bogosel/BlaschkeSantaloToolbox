"""The (A, P, T) diagram of convex polygons in one of three parametrizations
(--param); torsion by the FEM solver.

  support (default; Bogosel, arXiv 2203.06981): p in [0, 1]^N, vertices
      A_i = p_i r_i + q_i t_i, convexity p_{i+1} + p_{i-1} - 2 cos(2 pi/N) p_i >= 0
      as N linear constraints (problem.lincon).
  roof: bscvt.shapes.RoofFloor(N), a concave roof over a convex floor on a
      grid of N + 1 abscissae, 2N + 2 vertices, n = 2N + 1 parameters with
      bounds only (every point of the box is a convex polygon); Jacobian exact
      at the merged end vertices (convex_param.apt_roof).
  edges: the polygon with normals r_i described by its edge lengths l_i >= 0
      (perimeter 1; closure and scale eliminated, z = N - 3 free lengths in
      [0, 1/2], 3 linear constraints); Jacobian exact at corners
      (convex_param.apt_edges). N must be a multiple of 3.

The two families differ (the support polygon's vertices are the edge
midpoints of the polygon with support values p_i) and coincide for triangles
and as N grows. Same starting shapes for both: hulls of 12 random points.

    python examples/user_apt/run_support.py [--param support|edges|roof --N 48 --M0 20
        --nref 0 --n_jobs 4]

Coordinates x = 4 pi A/P^2, y = 8 pi T/A^2. Reference curves from the cached
lightning families (results/user_apt/families_lightning.npz, written by run.py).
Output: results/user_apt/apt_{param}{N}_fem_r{nref}.{npz,json,png}.
"""
import argparse
import collections
import functools
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process
import numpy as np                          # noqa: E402

import bscvt                                # noqa: E402
from bscvt.feasible import Feasible         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convex_param as cp                   # noqa: E402  (user code)
from run import rectangles                  # noqa: E402


PARAMS = {   # param: (F, vertices, polygon -> parameters)
    "support": (cp.apt_support, lambda x: cp.support(x)[0],
                lambda P, N: (lambda x: 0.9 * x / x.max())(cp.support_of_polygon(P, N))),
    "edges": (cp.apt_edges, lambda x: cp.edges(x)[0], cp.edges_of_polygon),
    "roof": (cp.apt_roof, lambda x: cp.roof_floor((len(x) - 1) // 2).vertices(x),
             lambda P, N: cp.roof_floor(N).from_polygon(P)),
}


def make_problem(N, n_jobs, solver="fem", param="support"):
    name = f"(4 pi A/P^2, 8 pi T/A^2), {param} N={N}, {solver}"
    F = functools.partial(PARAMS[param][0], solver=solver)
    if param == "roof":                     # bounds only (bscvt.shapes.RoofFloor)
        lb, ub = cp.roof_floor(N).bounds()
        return bscvt.UserFunction(F, n=2 * N + 1, lb=lb, ub=ub, box=(-0.1, 1.1, -0.1, 1.1),
                                  n_jobs=n_jobs, name=name)
    if param == "support":
        C = cp.convexity_matrix(N)
        return bscvt.UserFunction(F, n=N, lb=0.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1),
                                  n_jobs=n_jobs, lincon=(-C, np.zeros(N)), name=name)
    l0, L, _, elim = cp.edge_lengths(N)
    return bscvt.UserFunction(F, n=N - 3, lb=0.0, ub=0.5, box=(-0.1, 1.1, -0.1, 1.1),
                              n_jobs=n_jobs, lincon=(-L[elim], l0[elim]), name=name)


def initial_samples(p, M0, N, seed=0, m=12, param="support"):
    """Starting samples: hulls of m uniform random points in [-1, 1]^2 (the
    initial distribution of the hull runs), converted to the parameters
    (support: support values about the vertex mean, scaled to max p = 0.9;
    edges: edge lengths of the polygon with these support values, perimeter
    1); round-off violations of the constraints are removed by projection.
    (The toolbox's hit-and-run samples of the feasible polytope are all
    near-disks for N = 48: images within 0.01 of (1, 1).)"""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    X = []
    for _ in range(M0):
        Q = rng.uniform(-1, 1, (m, 2))
        X.append(PARAMS[param][2](Q[ConvexHull(Q).vertices], N))
    return Feasible(p).project(np.array(X))


def figure(res, tag, N, families, shape=None, label="support"):
    shape = shape or (lambda x: cp.support(x)[0])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull
    from bscvt.plotting import plot_boundary
    Y = res.Y
    dat = np.load(families)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    s = np.linspace(0, 1, 200)
    rx, ry = rectangles(np.geomspace(1e-3, 1, 200))
    for ax in axs:
        ax.plot(s, 2 * s / 3, "k:", lw=0.8)
        ax.plot(s, np.minimum(4 * s / 3, 1), "k:", lw=0.8)
        ax.plot(rx, ry, "-", c="0.5", lw=0.8, label="rectangles")
        ax.plot(*dat["tri"].T, "-", c="tab:green", lw=0.8, label="isosceles triangles")
        ax.plot(*dat["st"].T, "-", c="tab:purple", lw=0.8, label="stadiums")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r"$x = 4\pi A/P^2$")
        ax.set_ylabel(r"$y = 8\pi T/A^2$")
    axs[0].plot(Y[:, 0], Y[:, 1], ".", c="tab:red", ms=3, label=f"{label}, N = {N}")
    plot_boundary(res.boundary(), ax=axs[0], color="tab:red", lw=0.8)
    for k, yk in zip(range(3, 9), dat["reg"]):
        axs[0].plot(*yk, "ko", ms=3)
        axs[0].annotate(str(k), yk, textcoords="offset points", xytext=(-9, 2), fontsize=7)
    axs[0].legend(fontsize=7, loc="lower right")
    axs[0].set_title(f"fem, M = {len(Y)}; dotted: Polya/Makai and Saint-Venant bounds; "
                     "dots: regular k-gons", fontsize=8)
    hb = set(ConvexHull(Y).vertices)
    for i, x in enumerate(res.X):
        V = shape(x)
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
    ap.add_argument("--param", default="support", choices=sorted(PARAMS))
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--M0", type=int, default=20)
    ap.add_argument("--nref", type=int, default=0)
    ap.add_argument("--method", default="delaunay", choices=["spheres", "delaunay"])
    ap.add_argument("--strategy", default="auto", choices=["auto", "standard", "economical"])
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--out", default="results/user_apt")
    ap.add_argument("--no_diagnose", action="store_true")
    ap.add_argument("--plot_only", action="store_true", help="redraw from the saved result")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, f"apt_{args.param}{args.N}_fem_r{args.nref}")
    p = make_problem(args.N, args.n_jobs, param=args.param)
    if args.plot_only:
        res = bscvt.Result.load(tag, p)
    else:
        if not args.no_diagnose:
            bscvt.diagnose(p)
        t0 = time.perf_counter()
        X0 = initial_samples(p, args.M0, args.N, seed=0, param=args.param)
        res = bscvt.run(p, X0=X0, nref=args.nref, method=args.method,
                        strategy=args.strategy, seed=0)
        wall = time.perf_counter() - t0
        print(res.summary())
        print(p.summary())
        print(f"wall time {wall:.0f} s, of which evaluations {p.stats['time_eval']:.0f} s, "
              f"rest (Voronoi, QPs, optimizer) {wall - p.stats['time_eval']:.0f} s")
        res.save(tag)
        if p.failure_log:
            msgs = [str(e) for _, e in p.failure_log]
            np.savez(tag + "_failures.npz", X=np.array([x for x, _ in p.failure_log]),
                     messages=np.array(msgs))
            for m, c in collections.Counter(msg.split("\n")[0][:80] for msg in msgs).most_common():
                print(f"  failure x{c}: {m}")
    Fz = Feasible(p)
    for k, st in enumerate(res.stages):
        lb, ub = p.bounds()
        v = max(np.maximum(lb - st["X"], 0).max(), np.maximum(st["X"] - ub, 0).max())
        if p.lincon is not None:
            A, b = p.lincon
            v = max(v, np.maximum(st["X"] @ A.T - b, 0).max())
        print(f"stage {k}: M = {len(st['X'])}, max constraint violation {v:.1e}, "
              f"all feasible: {bool(Fz.contains(st['X'], tol=1e-9).all())}")
    Y = res.Y
    ratio = Y[:, 1] / (2 * Y[:, 0])
    print(f"T P^2/A^3 over the samples: [{ratio.min():.4f}, {ratio.max():.4f}] "
          f"(convex sets: [1/3, 2/3])")
    figure(res, tag, args.N, os.path.join(args.out, "families_lightning.npz"),
           shape=PARAMS[args.param][1], label=args.param)
    p.close()


if __name__ == "__main__":
    main()

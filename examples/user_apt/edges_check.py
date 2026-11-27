"""Lower side of the (A, P, T) diagram with the edge-vector parametrization.

    python examples/user_apt/edges_check.py [--ms 12 24 --random 2 --n_jobs 4]

Same support-function check as lower_check.py (minimize y - s x for the
slopes s of the stadium curve), but over convex polygons with m edges given
by m - 1 free edge vectors (apt.apt_edges). Starts per slope: the hull
optimum of lower_check.py for the same m (converted with
apt.edges_from_polygon) and `--random` random parameter vectors. Reported:
support values next to those of the hulls of m points, the number of edges
in use, and the smallest angle between consecutive edges (the
parametrization is not differentiable at angle 0).
Needs results/user_apt/lower_check.npz. Results: edges_check.{npz,png}.
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                   # noqa: E402
from scipy.optimize import minimize                  # noqa: E402
from scipy.spatial import ConvexHull                 # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apt import apt_edges, edge_polygon, edges_from_polygon   # noqa: E402


def objective(p, s):
    try:
        y, J = apt_edges(p)
    except Exception:
        return 1e3, np.zeros_like(p)                 # failed evaluation: reject
    return y[1] - s * y[0], J[1] - s * J[0]


def optimize(task):
    p0, s, maxiter = task
    t0 = time.perf_counter()
    r = minimize(objective, p0, args=(s,), jac=True, method="L-BFGS-B",
                 bounds=[(-1.0, 1.0)] * len(p0), options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9))
    return dict(p=r.x, y=apt_edges(r.x)[0], g=r.fun, nit=r.nit, nfev=r.nfev, msg=str(r.message),
                time=time.perf_counter() - t0)


def edge_stats(p):
    """Number of edges longer than 1e-6 of the perimeter and the smallest
    angle between consecutive edges (radians)."""
    V, _ = edge_polygon(p)
    E = np.roll(V, -1, 0) - V
    L = np.linalg.norm(E, axis=1)
    E = E[L > 1e-6 * L.sum()]
    a = np.arctan2(E[:, 1], E[:, 0])
    da = np.mod(np.roll(a, -1) - a, 2 * np.pi)
    return len(E), da.min()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/user_apt")
    ap.add_argument("--ms", type=int, nargs="+", default=[12, 24])
    ap.add_argument("--random", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    hull = dict(np.load(os.path.join(args.dir, "lower_check.npz"), allow_pickle=True))
    st = np.load(os.path.join(args.dir, "families_lightning.npz"))["st"]
    st = st[np.argsort(st[:, 0])]
    fn = os.path.join(args.dir, "edges_check.npz")
    if args.plot_only:
        out = dict(np.load(fn, allow_pickle=True))
        figure(args, out, hull, st)
        return
    from concurrent.futures import ProcessPoolExecutor
    slopes, xs = hull["slopes"], hull["xs"]
    rng = np.random.default_rng(args.seed)
    out = dict(xs=xs, slopes=slopes)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.n_jobs) as ex:
        for m in args.ms:
            n = m - 1
            tasks = []
            for j, s in enumerate(slopes):
                P = np.asarray(hull[f"m{m}_p"][j], float).reshape(-1, 2)
                tasks.append((edges_from_polygon(P[ConvexHull(P).vertices], n), s, args.maxiter))
                tasks += [(rng.uniform(-1, 1, 2 * n), s, args.maxiter) for _ in range(args.random)]
            res = list(ex.map(optimize, tasks))
            k = 1 + args.random
            groups = [res[j * k:(j + 1) * k] for j in range(len(slopes))]
            best = [min(g, key=lambda r: r["g"]) for g in groups]
            out[f"m{m}_g"] = np.array([b["g"] for b in best])
            out[f"m{m}_y"] = np.array([b["y"] for b in best])
            out[f"m{m}_p"] = np.array([b["p"] for b in best], dtype=object)
            out[f"m{m}_g_all"] = np.array([[r["g"] for r in g] for g in groups])
            out[f"m{m}_nit"] = np.array([b["nit"] for b in best])
            out[f"m{m}_msg"] = np.array([b["msg"] for b in best])
            stats = [edge_stats(b["p"]) for b in best]
            out[f"m{m}_nedges"] = np.array([s_[0] for s_ in stats])
            out[f"m{m}_minangle"] = np.array([s_[1] for s_ in stats])
            print(f"m = {m}: {len(tasks)} optimizations, {sum(r['nfev'] for r in res)} evaluations, "
                  f"{time.perf_counter() - t0:.0f} s so far")
    np.savez(fn, **out)
    print("\nsupport values g = min (y - s x) (smaller = lower); hull = lower_check.py")
    print(f"{'x':>5} " + " ".join(f"{'hull ' + str(m):>9} {'edges ' + str(m):>9}" for m in args.ms)
          + f" {'stadiums':>9}")
    for j, x in enumerate(xs):
        print(f"{x:5.2f} " + " ".join(f"{hull[f'm{m}_g'][j]:9.5f} {out[f'm{m}_g'][j]:9.5f}" for m in args.ms)
              + f" {np.min(st[:, 1] - slopes[j] * st[:, 0]):9.5f}")
    for m in args.ms:
        print(f"edges {m}: g per start (converted hull optimum, random...):")
        for j, x in enumerate(xs):
            print(f"   x={x:.1f}: " + " ".join(f"{g:9.5f}" for g in out[f'm{m}_g_all'][j]))
        print(f"   edges in use {out[f'm{m}_nedges'].tolist()}, smallest angle between edges "
              f"{np.round(out[f'm{m}_minangle'], 4).tolist()}, iterations {out[f'm{m}_nit'].tolist()}")
        print(f"   stop: {sorted(set(out[f'm{m}_msg']))}")
    figure(args, out, hull, st)


def figure(args, out, hull, st):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = sorted(int(k[1:-2]) for k in out if k.endswith("_g") and k[0] == "m")
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    ax = axs[0]
    ax.plot(*st.T, "-", c="tab:purple", lw=1, label="stadiums")
    for m, c in zip(ms, ["tab:red", "tab:blue"]):
        ax.plot(*hull[f"m{m}_y"].T, "o", mfc="none", c=c, ms=7, label=f"hull of {m} points")
        ax.plot(*out[f"m{m}_y"].T, "x", c=c, ms=7, label=f"{m} edge vectors")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.1, 1.0)
    ax.set_xlabel(r"$x = 4\pi A/P^2$")
    ax.set_ylabel(r"$y = 8\pi T/A^2$")
    ax.legend(fontsize=8)
    ax.set_title("lower side: support points, two parametrizations", fontsize=9)
    ax = axs[1]
    for j in range(len(out["xs"])):
        for r, (m, c) in enumerate(zip(ms, ["tab:red", "tab:blue"])):
            V, _ = edge_polygon(np.asarray(out[f"m{m}_p"][j], float))
            V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.4
            V = np.vstack([V, V[:1]])
            ax.plot(V[:, 0] + j, V[:, 1] - r, "-", c=c, lw=1)
        ax.text(j, 0.35, f"x={out['xs'][j]:.1f}", ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set_ylim(-len(ms) + 0.4, 0.9)
    ax.axis("off")
    ax.set_title("optimal shapes, edge vectors (rows: m = " + ", ".join(map(str, ms)) + ")", fontsize=9)
    fig.tight_layout()
    fn = os.path.join(args.dir, "edges_check.png")
    fig.savefig(fn, dpi=130)
    print("saved", fn)


if __name__ == "__main__":
    main()

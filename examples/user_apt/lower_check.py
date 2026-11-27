"""Direct check of the lower side of the (A, P, T) diagram.

    python examples/user_apt/lower_check.py [--run apt_m12_lightning_r2 --ms 12 24 --n_jobs 4]

For slopes s, minimize  g(p) = y(p) - s x(p)  (support function of the
diagram in the outward direction (s, -1)) over hulls of m points with
L-BFGS-B and the exact Jacobian of apt (lightning solver):
  - m = 12 (the parametrization of the run): started from the `starts`
    samples of the saved run with the lowest g. Tells whether the CVT
    samples reached the lower boundary of the m = 12 diagram.
  - larger m (default 24): started from the m = 12 optimum with extra points
    on its longest edges, pushed slightly outwards. Tells whether the
    boundary moves with a richer parametrization.
The slopes are those of the stadium curve at the x of `--xs`, and the
support values are compared with min over the stadium family of y - s x and
with the best sample of the run. Results: <dir>/lower_check.{npz,png}.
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
from apt import apt                                  # noqa: E402


def objective(p, s):
    try:
        y, J = apt(p)
    except Exception:
        return 1e3, np.zeros_like(p)                 # failed evaluation: reject
    return y[1] - s * y[0], J[1] - s * J[0]


def optimize(task):
    p0, s, maxiter = task
    t0 = time.perf_counter()
    r = minimize(objective, p0, args=(s,), jac=True, method="L-BFGS-B",
                 bounds=[(-1.0, 1.0)] * len(p0), options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9))
    y = apt(r.x)[0]
    return dict(p=r.x, y=y, g=r.fun, nit=r.nit, nfev=r.nfev, msg=str(r.message),
                time=time.perf_counter() - t0)


def enlarge(p, m):
    """m points from the hull of p: its vertices plus points on the longest
    edges, pushed outwards by 1e-3 of the size, scaled into [-0.9, 0.9]^2."""
    P = p.reshape(-1, 2)
    V = list(P[ConvexHull(P).vertices])
    while len(V) < m:
        W = np.array(V)
        L = np.linalg.norm(np.roll(W, -1, 0) - W, axis=1)
        i = int(np.argmax(L))
        a, b = W[i], W[(i + 1) % len(W)]
        d = b - a
        nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)   # outward (ccw hull)
        V.insert(i + 1, (a + b) / 2 + 1e-3 * np.ptp(W, 0).max() * nrm)
    Q = np.array(V)
    Q = (Q - Q.mean(0)) / np.abs(Q - Q.mean(0)).max() * 0.9
    return Q.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="apt_m12_lightning_r2")
    ap.add_argument("--dir", default="results/user_apt")
    ap.add_argument("--xs", type=float, nargs="+", default=[0.3, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--ms", type=int, nargs="+", default=[12, 24])
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--plot_only", action="store_true", help="redraw from lower_check.npz")
    args = ap.parse_args()
    if args.plot_only:
        dat = np.load(os.path.join(args.dir, args.run + ".npz"))
        st = np.load(os.path.join(args.dir, "families_lightning.npz"))["st"]
        out = dict(np.load(os.path.join(args.dir, "lower_check.npz"), allow_pickle=True))
        args.ms = sorted(int(k[1:-2]) for k in out if k.endswith("_g") and k[0] == "m")
        figure(args, out, dat["Y"], st[np.argsort(st[:, 0])])
        return
    from concurrent.futures import ProcessPoolExecutor

    dat = np.load(os.path.join(args.dir, args.run + ".npz"))
    X = dat[sorted(k for k in dat.files if k.startswith("X") and k[1:].isdigit())[-1]]
    Y = dat["Y"]
    st = np.load(os.path.join(args.dir, "families_lightning.npz"))["st"]
    st = st[np.argsort(st[:, 0])]
    # slopes of the stadium curve at the requested x (central differences)
    sl = np.gradient(st[:, 1], st[:, 0])
    slopes = np.interp(args.xs, st[:, 0], sl)
    m0 = X.shape[1] // 2
    out = dict(xs=np.array(args.xs), slopes=slopes)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.n_jobs) as ex:
        best_prev = None
        for m in args.ms:
            if m == m0:
                tasks = [(X[i], s, args.maxiter) for s in slopes
                         for i in np.argsort(Y[:, 1] - s * Y[:, 0])[:args.starts]]
                k = args.starts
            else:
                tasks = [(enlarge(b["p"], m), s, args.maxiter) for b, s in zip(best_prev, slopes)]
                k = 1
            res = list(ex.map(optimize, tasks))
            best = [min(res[j * k:(j + 1) * k], key=lambda r: r["g"]) for j in range(len(slopes))]
            out[f"m{m}_g"] = np.array([b["g"] for b in best])
            out[f"m{m}_y"] = np.array([b["y"] for b in best])
            out[f"m{m}_p"] = np.array([b["p"] for b in best], dtype=object)
            out[f"m{m}_nit"] = np.array([b["nit"] for b in best])
            out[f"m{m}_msg"] = np.array([b["msg"] for b in best])
            print(f"m = {m}: {len(tasks)} optimizations, {sum(r['nfev'] for r in res)} evaluations, "
                  f"{time.perf_counter() - t0:.0f} s so far")
            best_prev = best
    g_samples = np.array([np.min(Y[:, 1] - s * Y[:, 0]) for s in slopes])
    g_stadium = np.array([np.min(st[:, 1] - s * st[:, 0]) for s in slopes])
    out.update(g_samples=g_samples, g_stadium=g_stadium)
    print("\nsupport values g = min (y - s x) on the lower side (smaller = lower):")
    head = f"{'x':>5} {'slope':>7} {'samples':>9} " + " ".join(f"{'m=' + str(m):>9}" for m in args.ms) + f" {'stadiums':>9}"
    print(head)
    for j, (x, s) in enumerate(zip(args.xs, slopes)):
        print(f"{x:5.2f} {s:7.4f} {g_samples[j]:9.5f} "
              + " ".join(f"{out[f'm{m}_g'][j]:9.5f}" for m in args.ms) + f" {g_stadium[j]:9.5f}")
    for m in args.ms:
        print(f"m = {m}: iterations {out[f'm{m}_nit'].tolist()}; stop: {sorted(set(out[f'm{m}_msg']))}")
    np.savez(os.path.join(args.dir, "lower_check.npz"), **out)
    figure(args, out, Y, st)


def figure(args, out, Y, st):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    ax = axs[0]
    ax.plot(Y[:, 0], Y[:, 1], ".", c="0.6", ms=3, label=f"samples ({args.run})")
    ax.plot(*st.T, "-", c="tab:purple", lw=1, label="stadiums")
    cols = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
    for c, m in zip(cols, args.ms):
        ax.plot(*out[f"m{m}_y"].T, "o", mfc="none", c=c, ms=7, label=f"optimized, m = {m}")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.1, 1.0)
    ax.set_xlabel(r"$x = 4\pi A/P^2$")
    ax.set_ylabel(r"$y = 8\pi T/A^2$")
    ax.legend(fontsize=8)
    ax.set_title("lower side: support points for the slopes of the stadium curve", fontsize=9)
    ax = axs[1]                                       # the optimal shapes
    for j in range(len(out["xs"])):
        for r, (c, m) in enumerate(zip(cols, args.ms)):
            P = np.asarray(out[f"m{m}_p"][j], float).reshape(-1, 2)
            V = P[ConvexHull(P).vertices]
            V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.4
            V = np.vstack([V, V[:1]])
            ax.plot(V[:, 0] + j, V[:, 1] - r, "-", c=c, lw=1)
            ax.text(j, -r - 0.3, f"{len(V) - 1}", ha="center", fontsize=7)
        ax.text(j, 0.35, f"x={out['xs'][j]:.1f}", ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set_ylim(-len(args.ms) + 0.4, 0.9)
    ax.axis("off")
    ax.set_title("optimal shapes (rows: m = " + ", ".join(map(str, args.ms))
                 + "; numbers: hull vertices)", fontsize=9)
    fig.tight_layout()
    fn = os.path.join(args.dir, "lower_check.png")
    fig.savefig(fn, dpi=130)
    print("saved", fn)


if __name__ == "__main__":
    main()

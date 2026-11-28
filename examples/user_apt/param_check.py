"""Compare convex-shape parametrizations on the boundary of the (A, P, T)
diagram (FEM torsion solver, no toolbox involved).

    python examples/user_apt/param_check.py [--params hull12 gauge24 ... --n_jobs 4]

For directions on the lower side (slopes s of the stadium curve) minimize
g = y - s x; on the upper side (slopes of the isosceles-triangle curve and of
the chords triangle-square, square-pentagon) maximize g. The families are
used only for the directions and as reference values, not as starting
points. Starts per direction: the best sample of the saved CVT run for that
direction, and a random convex polygon (hull of 12 random points), both
converted to each parametrization:
  hull12              hull of 12 points in [-1,1]^2 (L-BFGS-B, box)
  support<N>, gauge<N> Bogosel 2022 (SLSQP with the N linear convexity
                       inequalities, box [0,1] / [1e-3,1])
  snn<m>              Martinet 2026, gauge p(u) = beta LSE(W^T u), 96 samples
                       (L-BFGS-B, box W in [-500, 500], log beta in [log 1e-3, log 10])
Results are saved after each parametrization: <dir>/param_check.npz, .png.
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
import convex_param as cp                            # noqa: E402
from apt import apt                                  # noqa: E402

SOLVER = "fem"


def make_param(name):
    """(evaluate(x) -> (y, J), bounds, constraints, from_polygon(P) -> x0, method)."""
    if name == "hull12":
        def ev(x):
            return apt(x, solver=SOLVER)

        def conv(P):
            Q = (P - P.mean(0)) / np.abs(P - P.mean(0)).max() * 0.9
            Q = np.vstack([Q, np.repeat(Q[:1], 12 - len(Q), 0)]) if len(Q) < 12 else Q[:12]
            return Q.ravel()
        return ev, [(-1.0, 1.0)] * 24, None, conv, "L-BFGS-B"
    kind = name.rstrip("0123456789")
    N = int(name[len(kind):])
    if kind in ("support", "gauge"):
        fmap = cp.support if kind == "support" else cp.gauge
        C = cp.convexity_matrix(N)
        cons = [dict(type="ineq", fun=lambda x: C @ x, jac=lambda x: C)]

        def ev(x):
            return cp.xy_param(*fmap(x), solver=SOLVER)

        if kind == "support":
            def conv(P):
                p = cp.support_of_polygon(P, N)
                return 0.9 * p / p.max()
            bounds = [(0.0, 1.0)] * N
        else:
            def conv(P):
                g = 1 / cp.radial_of_polygon(P, N)
                return np.maximum(0.9 * g / g.max(), 1e-3)
            bounds = [(1e-3, 1.0)] * N
        return ev, bounds, cons, conv, "SLSQP"
    if kind == "snn":
        m = N

        def ev(x):
            return cp.xy_param(*cp.snn(x), solver=SOLVER)

        def conv(P):
            Q = (P - P.mean(0)) / np.abs(P - P.mean(0)).max()
            return cp.snn_of_polygon(Q, m, beta=0.05, rng=0)
        bounds = [(-500.0, 500.0)] * (2 * m) + [(np.log(1e-3), np.log(10.0))]
        return ev, bounds, None, conv, "L-BFGS-B"
    raise ValueError(name)


class _Stop(Exception):
    pass


def optimize(task):
    name, x0, sign, s, maxiter, tmax = task
    ev, bounds, cons, _, method = make_param(name)
    t0 = time.perf_counter()
    best = dict(f=np.inf, x=x0)
    lo, hi = np.array(bounds).T
    C = cons[0]["jac"](x0) if cons else None

    def feasible(x):                                   # SLSQP evaluates infeasible points
        ok = np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12)
        if C is not None:
            ok = ok and (C @ x).min() >= -1e-10 * np.abs(x).max()
        return ok

    def fun(x):
        try:
            y, J = ev(x)
        except Exception:
            return 1e3, np.zeros_like(x)
        f = sign * (y[1] - s * y[0])
        if f < best["f"] and feasible(x):
            best.update(f=f, x=x.copy())
        return f, sign * (J[1] - s * J[0])

    def cb(*args):
        if time.perf_counter() - t0 > tmax:
            raise StopIteration
    opts = dict(maxiter=maxiter)
    if method == "SLSQP":
        opts["ftol"] = 1e-10
    else:
        opts.update(ftol=1e-12, gtol=1e-9)
    msg = ""
    try:
        r = minimize(fun, x0, jac=True, method=method, bounds=bounds,
                     constraints=cons or (), options=opts, callback=cb)
        msg = str(r.message)
    except Exception as e:                            # noqa: BLE001
        msg = f"stopped: {type(e).__name__}"
    x = best["x"]
    try:
        y = ev(x)[0]
    except Exception:                                  # noqa: BLE001
        y = np.array([np.nan, np.nan])
    ratio = y[1] / (2 * y[0])                          # T P^2 / A^3 in [1/3, 2/3] for convex sets
    if not (1 / 3 - 1e-6 <= ratio <= 2 / 3 + 1e-6):
        msg += f" | WARNING: T P^2/A^3 = {ratio:.4f} outside [1/3, 2/3]"
    return dict(name=name, x=x, y=y, g=sign * best["f"], f=best["f"], msg=msg,
                time=time.perf_counter() - t0)


def directions(fam):
    st, tri, reg = fam["st"], fam["tri"], fam["reg"]
    st = st[np.argsort(st[:, 0])]
    # run.py stores the isosceles triangles with heights geomspace(0.01, sqrt(3)/2, 25)
    # (flat ones, up to the equilateral triangle) followed by taller ones
    tri = tri[:25]
    lo_x = np.array([0.3, 0.5, 0.6, 0.7, 0.8, 0.9])
    lo_s = np.interp(lo_x, st[:, 0], np.gradient(st[:, 1], st[:, 0]))
    tri_ok = tri
    up_x = np.array([0.2, 0.4, 0.55])
    up_s = list(np.interp(up_x, tri_ok[:, 0], np.gradient(tri_ok[:, 1], tri_ok[:, 0])))
    up_s += [(reg[1, 1] - reg[0, 1]) / (reg[1, 0] - reg[0, 0]),     # triangle - square
             (reg[2, 1] - reg[1, 1]) / (reg[2, 0] - reg[1, 0])]     # square - pentagon
    D = [("lower", +1, s, f"x~{x:.1f}") for x, s in zip(lo_x, lo_s)]
    D += [("upper", -1, s, lab) for s, lab in zip(up_s, [f"x~{x:.2f}" for x in up_x] + ["3-4", "4-5"])]
    # lower reference: dense stadium family (stadium_dense_194.npz, 120 stadiums
    # approximated by 194-gons, FEM), if present, else the cached family
    dense = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results",
                         "user_apt", "stadium_dense_194.npz")
    if os.path.exists(dense):
        st = np.load(dense)["XY"]
    ref = []
    for side, sign, s, _ in D:
        if side == "lower":
            ref.append(np.min(st[:, 1] - s * st[:, 0]))
        else:
            ref.append(max(np.max(tri[:, 1] - s * tri[:, 0]), np.max(reg[:, 1] - s * reg[:, 0])))
    return D, np.array(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="apt_m12_lightning_r2")
    ap.add_argument("--dir", default="results/user_apt")
    ap.add_argument("--params", nargs="+",
                    default=["hull12", "gauge24", "support24", "snn12", "gauge48", "support48", "snn24"])
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--tmax", type=float, default=240.0, help="seconds per optimization")
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    fn = os.path.join(args.dir, "param_check.npz")
    fam = np.load(os.path.join(args.dir, "families_lightning.npz"))
    D, ref = directions(fam)
    if args.plot_only:
        figure(args, dict(np.load(fn, allow_pickle=True)), D, ref, fam)
        return
    dat = np.load(os.path.join(args.dir, args.run + ".npz"))
    X = dat[sorted(k for k in dat.files if k.startswith("X") and k[1:].isdigit())[-1]]
    Y = dat["Y"]
    rng = np.random.default_rng(args.seed)
    starts = []                                          # per direction: (sample polygon, random polygon)
    for side, sign, s, _ in D:
        i = int(np.argmin(sign * (Y[:, 1] - s * Y[:, 0])))
        Ps = X[i].reshape(-1, 2)
        Pr = rng.uniform(-1, 1, (12, 2))
        starts.append([Ps[ConvexHull(Ps).vertices], Pr[ConvexHull(Pr).vertices]])
    out = dict(np.load(fn, allow_pickle=True)) if os.path.exists(fn) else {}
    out.update(sides=np.array([d[0] for d in D]), slopes=np.array([d[2] for d in D]),
               labels=np.array([d[3] for d in D]), ref=ref,
               g_samples=np.array([sign * np.min(sign * (Y[:, 1] - s * Y[:, 0])) for _, sign, s, _ in D]))
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    t0 = time.perf_counter()
    ex = ProcessPoolExecutor(args.n_jobs)
    if True:
        for name in args.params:
            conv = make_param(name)[3]
            tasks = [(name, conv(P), sign, s, args.maxiter, args.tmax)
                     for (side, sign, s, _), Ps in zip(D, starts) for P in Ps]
            try:
                res = list(ex.map(optimize, tasks))
            except BrokenProcessPool as e:
                print(f"{name}: worker pool broken ({e}); skipped", flush=True)
                ex.shutdown(cancel_futures=True)
                ex = ProcessPoolExecutor(args.n_jobs)
                continue
            best = [min(res[2 * j:2 * j + 2], key=lambda r: r["f"]) for j in range(len(D))]
            out[f"{name}_g"] = np.array([b["g"] for b in best])
            out[f"{name}_g_starts"] = np.array([[r["g"] for r in res[2 * j:2 * j + 2]] for j in range(len(D))])
            out[f"{name}_y"] = np.array([b["y"] for b in best])
            out[f"{name}_x"] = np.array([b["x"] for b in best], dtype=object)
            out[f"{name}_msg"] = np.array([b["msg"] for b in best])
            out[f"{name}_time"] = np.array([r["time"] for r in res])
            np.savez(fn, **out)
            print(f"{name}: {len(tasks)} optimizations, {np.sum(out[f'{name}_time']):.0f} s CPU, "
                  f"{time.perf_counter() - t0:.0f} s elapsed; saved", flush=True)
    ex.shutdown()
    report(out, D, ref)
    for name in args.params:
        if name + "_msg" in out:
            for j, m in enumerate(out[name + "_msg"]):
                if "WARNING" in m:
                    print(f"{name} {D[j][0]} {D[j][3]}: {m}")
    figure(args, out, D, ref, fam)


def report(out, D, ref):
    names = [k[:-2] for k in out if k.endswith("_g") and k not in ("ref_g",) and not k.startswith("g_")]
    print("\nsupport values g = y - s x (lower side: smaller is better; upper side: larger is better)")
    print(f"{'side':6s} {'dir':6s} {'samples':>9s} " + " ".join(f"{n:>10s}" for n in names) + f" {'family':>9s}")
    for j, (side, sign, s, lab) in enumerate(D):
        print(f"{side:6s} {lab:6s} {out['g_samples'][j]:9.5f} "
              + " ".join(f"{out[n + '_g'][j]:10.5f}" for n in names) + f" {ref[j]:9.5f}")


def figure(args, out, D, ref, fam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [k[:-2] for k in out if k.endswith("_g") and not k.startswith("g_")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax = axs[0]
    st, tri, reg = fam["st"], fam["tri"], fam["reg"]
    ax.plot(*st[np.argsort(st[:, 0])].T, "-", c="tab:purple", lw=1, label="stadiums")
    ax.plot(*tri[np.argsort(tri[:, 0])].T, "-", c="tab:green", lw=1, label="isosceles triangles")
    ax.plot(*reg.T, "ko", ms=3, label="regular 3..8-gons")
    marks = "osD^vx+*"
    for n, mk in zip(names, marks):
        ax.plot(*out[n + "_y"].T, mk, mfc="none", ms=6, label=n)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$x = 4\pi A/P^2$")
    ax.set_ylabel(r"$y = 8\pi T/A^2$")
    ax.legend(fontsize=7)
    ax = axs[1]
    for j in range(len(D)):
        for r, n in enumerate(names):
            x = np.asarray(out[n + "_x"][j], float)
            try:
                V = _vertices(n, x)
            except Exception:                         # noqa: BLE001
                continue
            V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.42
            V = np.vstack([V, V[:1]])
            ax.plot(V[:, 0] + j, V[:, 1] - r, "-", lw=0.8, c=f"C{r}")
        ax.text(j, 0.4, f"{D[j][0][:2]} {D[j][3]}", ha="center", fontsize=6)
    for r, n in enumerate(names):
        ax.text(-0.9, -r, n, ha="right", va="center", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-2, len(D) - 0.5)
    ax.axis("off")
    ax.set_title("optimal shapes per direction (columns) and parametrization (rows)", fontsize=9)
    fig.tight_layout()
    fn = os.path.join(args.dir, "param_check.png")
    fig.savefig(fn, dpi=130)
    print("saved", fn)


def _vertices(name, x):
    if name == "hull12":
        P = x.reshape(-1, 2)
        return P[ConvexHull(P).vertices]
    kind = name.rstrip("0123456789")
    return {"support": cp.support, "gauge": cp.gauge, "snn": cp.snn}[kind](x)[0]


if __name__ == "__main__":
    main()

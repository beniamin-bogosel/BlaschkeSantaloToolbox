"""Compare saved (A, P, T) diagrams (hulls of points, support parametrization)
with the reference families and with the direct optimizations of
param_check.py. No evaluation of F.

    python examples/user_apt/compare_support.py [--support apt_support48_fem_r2
        (or any run of run_support.py, e.g. apt_edges48_fem_r2)
        --hulls apt_m12_lightning_r2 apt_m12_freefem_r1]

Tables:
  * lower side: vertical distance from the lower convex hull of the images to
    the stadium curve (dense 194-gon reference, stadium_dense_194.npz);
  * upper side: vertical distance from the upper convex hull of the images to
    the isosceles-triangle curve (families_lightning.npz), x <= 0.6;
    beyond: the largest excess of the images over the chords between the
    regular polygons;
  * support values g = y - s x of the image sets in the 11 directions of
    param_check.py (min on the lower side, max on the upper side), against
    the reference and the best direct optimization (support48, hull12).
Figure: <dir>/<support run>_compare.png (lower and upper close-ups).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convex_param as cp                      # noqa: E402

XS_LOW = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
XS_UP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55]


def load_run(d, name):
    z = np.load(os.path.join(d, name + ".npz"), allow_pickle=True)
    with open(os.path.join(d, name + ".json")) as f:
        meta = json.load(f)
    stages = sorted(int(k[1:]) for k in z.files if k[0] == "X" and k[1:].isdigit())
    X = z[f"X{stages[-1]}"] if stages else None   # Result.save layout: last stage
    return z["Y"], X, meta


def hull_side(Y, lower=True):
    """Lower (or upper) part of the convex hull of Y as a function of x."""
    H = Y[ConvexHull(Y).vertices]
    i0, i1 = np.argmin(H[:, 0]), np.argmax(H[:, 0])
    n = len(H)
    # ConvexHull vertices are counter-clockwise: from leftmost to rightmost is the lower side
    idx = [(i0 + k) % n for k in range(((i1 - i0) % n) + 1)]
    if not lower:
        idx = [(i1 + k) % n for k in range(((i0 - i1) % n) + 1)][::-1]
    S = H[idx]
    return interp1d(S[:, 0], S[:, 1], bounds_error=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--support", default="apt_support48_fem_r2")
    ap.add_argument("--hulls", nargs="+", default=["apt_m12_lightning_r2", "apt_m12_freefem_r1"])
    ap.add_argument("--dir", default="results/user_apt")
    args = ap.parse_args()
    d = args.dir
    st = np.load(os.path.join(d, "stadium_dense_194.npz"))["XY"]
    st = st[np.argsort(st[:, 0])]
    f_st = interp1d(st[:, 0], st[:, 1], kind="cubic", bounds_error=False)
    fam = np.load(os.path.join(d, "families_lightning.npz"))
    tri = fam["tri"][:25]                       # the branch from thin to equilateral
    tri = tri[np.argsort(tri[:, 0])]
    f_tri = interp1d(tri[:, 0], tri[:, 1], kind="cubic", bounds_error=False)
    reg = fam["reg"]                            # regular 3..8-gons

    runs = [args.support] + args.hulls
    data = {r: load_run(d, r) for r in runs}

    print("lower side: y(lower hull of the images) - y(stadium), at x =")
    print("  %-24s" % "run" + "".join(f"{x:>8.2f}" for x in XS_LOW) + "      M   min x")
    for r in runs:
        Y = data[r][0]
        lo = hull_side(Y, lower=True)
        gaps = [lo(x) - f_st(x) for x in XS_LOW]
        print("  %-24s" % r + "".join("     -  " if not np.isfinite(g) else f"{g:8.4f}" for g in gaps)
              + f"  {len(Y):5d}  {Y[:, 0].min():.3f}")
    below = {r: int(np.sum(data[r][0][:, 1] < f_st(data[r][0][:, 0]) - 1e-6)) for r in runs}
    print("  images below the stadium curve (by more than 1e-6):", below)

    print("\nupper side: y(isosceles triangles) - y(upper hull of the images), at x =")
    print("  %-24s" % "run" + "".join(f"{x:>8.2f}" for x in XS_UP))
    for r in runs:
        up = hull_side(data[r][0], lower=False)
        print("  %-24s" % r + "".join(f"{f_tri(x) - up(x):8.4f}" for x in XS_UP))
    print("  largest excess of the images over the chords between regular k-gons (k, k+1):")
    for r in runs:
        Y = data[r][0]
        ex = []
        for k in range(len(reg) - 1):
            (xa, ya), (xb, yb) = reg[k], reg[k + 1]
            m = (Y[:, 0] > xa) & (Y[:, 0] < xb)
            ex.append(np.max(Y[m, 1] - (ya + (yb - ya) * (Y[m, 0] - xa) / (xb - xa))) if m.any() else np.nan)
        print("  %-24s" % r + "".join(f"  {k + 3}-{k + 4}: {e:+.4f}" for k, e in enumerate(ex)))

    pc = os.path.join(d, "param_check.npz")
    if os.path.exists(pc):
        P = np.load(pc, allow_pickle=True)
        print("\nsupport values g = y - s x (lower: min, upper: max); reference, direct "
              "optimizations (param_check) and the image sets:")
        hdr = ["reference", "opt support48", "opt hull12"] + runs
        print("  %-12s" % "direction" + "".join(f"{h[:22]:>24s}" for h in hdr))
        for i in range(len(P["slopes"])):
            s, side = float(P["slopes"][i]), str(P["sides"][i])
            vals = [float(P["ref"][i]), float(P["support48_g"][i]), float(P["hull12_g"][i])]
            for r in runs:
                g = data[r][0][:, 1] - s * data[r][0][:, 0]
                vals.append(g.min() if side == "lower" else g.max())
            print("  %-12s" % f"{side[:2]} {P['labels'][i]}" + "".join(f"{v:24.5f}" for v in vals))

    # figure: close-ups of the support run with the hull run's convex hull
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ys, Xs, meta = data[args.support]
    vertices = cp.edges if "edge" in meta["problem"] else cp.support   # run_support.py --param
    if "roof" in meta["problem"]:
        vertices = lambda x: (cp.roof_floor((len(x) - 1) // 2).vertices(x), None)  # noqa: E731
    Yh = data[args.hulls[0]][0]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (xl, yl, which) in zip(axs, [((0.15, 1.0), (0.1, 1.0), "lower"),
                                          ((0.0, 0.8), (0.0, 0.95), "upper")]):
        ax.plot(*st.T, "-", c="tab:purple", lw=1, label="stadiums (194-gons)")
        ax.plot(*fam["tri"].T, "-", c="tab:green", lw=1, label="isosceles triangles")
        ax.plot(*reg.T, "ko", ms=3)
        for H, c, lab in [(Ys, "tab:red", args.support), (Yh, "0.4", args.hulls[0])]:
            hv = ConvexHull(H).vertices
            ax.plot(*H[np.r_[hv, hv[:1]]].T, "--", c=c, lw=0.7, label=f"convex hull: {lab}")
        ax.plot(Ys[:, 0], Ys[:, 1], ".", c="tab:red", ms=3)
        if Xs is not None:
            for i, x in enumerate(Xs):
                if not (xl[0] < Ys[i, 0] < xl[1] and yl[0] < Ys[i, 1] < yl[1]):
                    continue
                V = vertices(x)[0]
                V = (V - V.mean(0)) / np.ptp(V, 0).max() * 0.03
                V = np.vstack([V, V[:1]])
                ax.plot(Ys[i, 0] + V[:, 0], Ys[i, 1] + V[:, 1], "-", lw=0.5, c="tab:blue")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(r"$x = 4\pi A/P^2$")
        ax.set_ylabel(r"$y = 8\pi T/A^2$")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title(f"{which} side, {args.support}: M = {len(Ys)}", fontsize=9)
    fig.tight_layout()
    out = os.path.join(d, args.support + "_compare.png")
    fig.savefig(out, dpi=130)
    print("\nsaved", out)


if __name__ == "__main__":
    main()

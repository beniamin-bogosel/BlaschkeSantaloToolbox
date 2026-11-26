"""Extract the boundary of computed diagrams and compare with known curves
(Section 4.4 of the paper): exact for (tr, det), d = 2, and for the
Finsler-Hadwiger diagram; conjectured in Section 4.6 for (tr, det), d = 3.

Run examples/algorithm3.py (--d 2, --d 3) and examples/finsler_hadwiger.py first.

    python examples/boundary.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bscvt import Result, distance_to_curve
from bscvt.plotting import plot_boundary
from bscvt.problems import FinslerHadwiger, TrDet

CASES = [("(tr, det), d = 2 (exact)", TrDet(2), "results/algorithm3/d2_spheres"),
         ("(tr, det), d = 3 (conjecture, Sec. 4.6)", TrDet(3), "results/algorithm3/d3_spheres"),
         ("Finsler-Hadwiger (exact, arXiv:2508.06285)", FinslerHadwiger(),
          "results/finsler_hadwiger/fh_delaunay")]


def main():
    fig, axs = plt.subplots(1, len(CASES), figsize=(5.2 * len(CASES), 5))
    rows = []
    for ax, (title, p, path) in zip(axs, CASES):
        res = Result.load(path, p)
        b = res.boundary()
        ref = p.exact_boundary(4000) if isinstance(p, FinslerHadwiger) else p.reference_boundary()
        d = distance_to_curve(b.loops[0], ref)
        rows.append(dict(case=title, M=len(res.X), loops=len(b.loops), spacing=b.spacing, **d))
        print(rows[-1])
        Y = res.Y
        ax.plot(Y[:, 0], Y[:, 1], ".", c="0.6", ms=1.5 if len(Y) > 500 else 4)
        plot_boundary(b, ax=ax, reference=ref)
        ax.set_title(f"{title}\nM = {len(Y)}, Hausdorff = {d['hausdorff']:.3g}"
                     f" ({d['hausdorff'] / b.spacing:.2f} h)", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/boundary_comparison.png", dpi=150)
    with open("results/boundary_comparison.json", "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()

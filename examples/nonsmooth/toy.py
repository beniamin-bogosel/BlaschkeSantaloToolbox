"""Toy non-smooth diagram with an exact image (requires shapely for the metrics).

h in [0.1, 1]^n,  F(h) = (min h / max h, mean h / max h).
Image: 0.1 <= a <= 1,  (1 + (n-1) a)/n <= b <= (a + n - 1)/n.
Upper edge: n-1 coordinates tied at the max; lower edge: n-1 tied at the min.

Variants
  exact      : min/max with the Jacobian of the arg-min / arg-max piece
  pnorm(p)   : max ~ ||h||_p, min ~ ||h||_{-p}   (homogeneous: keeps the
               scale invariance; relative bias at most n^(1/p))
"""
import numpy as np
from shapely.geometry import Polygon

import bscvt

LO = 0.1


def exact_polygon(n, k=400):
    a = np.linspace(LO, 1, k)
    up = np.c_[a, (a + n - 1) / n]
    lo = np.c_[a, (1 + (n - 1) * a) / n]
    return np.vstack([lo, up[::-1]])


class Toy(bscvt.Problem):
    lb, ub = LO, 1.0
    box = (0.0, 1.05, 0.1, 1.0)

    def __init__(self, n=12, p=None):
        self.n, self.p = n, p
        self.name = f"toy n={n} " + ("exact" if p is None else f"p={p}")

    def _maxmin(self, H):
        M, n = H.shape
        if self.p is None:
            i, j = H.argmax(1), H.argmin(1)
            mx, mn = H[np.arange(M), i], H[np.arange(M), j]
            gmx = np.zeros_like(H); gmx[np.arange(M), i] = 1
            gmn = np.zeros_like(H); gmn[np.arange(M), j] = 1
            return mx, gmx, mn, gmn
        p = self.p
        s = H.max(1, keepdims=True)                     # overflow-safe
        Q = H / s
        Sp = (Q ** p).sum(1)
        mx = s[:, 0] * Sp ** (1 / p)
        gmx = (Q ** (p - 1)) * Sp[:, None] ** (1 / p - 1)
        t = H.min(1, keepdims=True)
        R = H / t
        Sm = (R ** -p).sum(1)
        mn = t[:, 0] * Sm ** (-1 / p)
        gmn = (R ** (-p - 1)) * Sm[:, None] ** (-1 / p - 1)
        return mx, gmx, mn, gmn

    def F_and_jac(self, X):
        H = np.atleast_2d(X)
        mx, gmx, mn, gmn = self._maxmin(H)
        mean = H.mean(1)
        a, b = mn / mx, mean / mx
        Ja = gmn / mx[:, None] - (mn / mx ** 2)[:, None] * gmx
        Jb = 1 / (H.shape[1] * mx[:, None]) - (mean / mx ** 2)[:, None] * gmx
        return np.c_[a, b], np.stack([Ja, Jb], 1)

    def F(self, X):
        return self.F_and_jac(X)[0]


def metrics(Y, n, alpha=1.5):
    """Coverage of the exact image and boundary distance (exact F images)."""
    ex = exact_polygon(n)
    P_ex = Polygon(ex)
    b = bscvt.extract_boundary(Y, alpha=alpha)
    P_b = Polygon(b.loops[0])
    d = bscvt.distance_to_curve(b.loops[0], ex)
    hull = Polygon(Y[__import__("scipy.spatial", fromlist=["ConvexHull"]).ConvexHull(Y).vertices])
    return dict(M=len(Y), coverage=P_b.intersection(P_ex).area / P_ex.area,
                hull_cov=hull.area / P_ex.area,
                hausdorff=d["hausdorff"], mean_dist=d["mean"], spacing=b.spacing)


class ToyTieJac(Toy):
    """Exact values, Jacobian of the p-norm surrogate (weights over near ties)."""

    def __init__(self, n=12, p=320):
        super().__init__(n, None)
        self.pj = p
        self.name = f"toy n={n} exact values, p={p} Jacobian"

    def F_and_jac(self, X):
        Y, _ = Toy.F_and_jac(self, X)
        _, J = Toy(self.n, self.pj).F_and_jac(X)
        return Y, J

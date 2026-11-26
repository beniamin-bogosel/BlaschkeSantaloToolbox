"""Section 5: area A, perimeter P and polar moment of inertia W of planar
convex sets with two axes of symmetry; F = (scale * A / P^2, A^2 / W).

Parametrization (scale invariance allows fixing the half-width to 1): the
boundary in the first quadrant is the graph of a concave, non-increasing
function on [0, 1], sampled at x_j = j/N, j = 0..N, plus the vertical segment
{1} x [0, y_N]. Parameters x = (w, k_0, ..., k_{N-1}) in [0, 1]^(N+1):
    y_N = w,   y_j = w + sum_l (N - max(j, l)) k_l   (j < N),
i.e. w is the height at x = 1 and the k_l >= 0 are second differences, so
every parameter in the box gives a convex polygon. Quantities are computed
on the quarter polygon (0,0), (1,0), (1,y_N), ..., (0,y_0) and multiplied by 4.
"""
import numpy as np

from .. import geometry
from ..problem import Problem


class ConvexShapes(Problem):
    def __init__(self, n=50, scale=100.0, box=(-1.0, 9.0, -1.0, 7.0), ub=1.0):
        self.n = n
        self.N = N = n - 1
        self.scale = scale
        self.lb, self.ub = 0.0, ub
        self.box = box
        self.name = f"convex shapes, 2 axes of symmetry, n={n}"
        j = np.arange(N)
        AA = N - np.maximum(j[:, None], j[None, :])            # (N, N)
        # y of the profile points j = 0..N as a linear map of the parameters
        Dprof = np.zeros((N + 1, n))
        Dprof[:, 0] = 1.0
        Dprof[:N, 1:] = AA
        # quarter polygon: (0,0), (1,0), then profile from j = N down to 0
        m = N + 3
        self._Dy = np.zeros((m, n))
        self._Dy[2:] = Dprof[::-1]
        self._xv = np.r_[0.0, 1.0, np.linspace(1.0, 0.0, N + 1)]

    def polygons(self, X):
        """Quarter polygons (M, N+3, 2) of the samples X (M, n)."""
        X = np.asarray(X, float)
        Y = X @ self._Dy.T
        Xv = np.broadcast_to(self._xv, Y.shape)
        return np.stack([Xv, Y], -1)

    def full_polygon(self, x):
        """Vertices of the whole (symmetric) polygon of one sample."""
        Q = self.polygons(np.asarray(x, float)[None])[0][2:]   # profile, x: 1 -> 0
        up = np.vstack([Q, Q[-2::-1] * [-1, 1]])               # x: 1 -> -1
        return np.vstack([up, up[-2:0:-1] * [1, -1]])

    def APW(self, X):
        """A, P, W and their gradients (M,), (M, n)."""
        V = self.polygons(X)
        A, gA = geometry.area(V)
        P, gP = geometry.chain_length(V[:, 1:])
        W, gW = geometry.polar_moment(V)
        gP = np.concatenate([np.zeros_like(gP[:, :1]), gP], axis=1)
        dy = lambda g: g[..., 1] @ self._Dy                  # chain rule (only y moves)
        return 4 * A, 4 * P, 4 * W, 4 * dy(gA), 4 * dy(gP), 4 * dy(gW)

    # the all-zero parameter (degenerate segment, A = P - 4 = W = 0) is
    # the only point where W = 0; there F = (0, 0) and the Jacobian is set to 0
    def F_and_jac(self, X):
        A, P, W, gA, gP, gW = self.APW(X)
        s = self.scale
        rP = A / P                                    # P >= 4 > 0
        rW = np.divide(A, W, out=np.zeros_like(A), where=W > 0)
        F1 = s * rP / P
        F2 = A * rW
        J1 = s * (gA - 2 * rP[:, None] * gP) / (P ** 2)[:, None]
        J2 = 2 * rW[:, None] * gA - (rW ** 2)[:, None] * gW
        return np.c_[F1, F2], np.stack([J1, J2], axis=1)

    def F(self, X):
        A, P, W = self.APW(X)[:3]
        rW = np.divide(A, W, out=np.zeros_like(A), where=W > 0)
        return np.c_[self.scale * A / P ** 2, A * rW]

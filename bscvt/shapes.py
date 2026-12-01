"""Parametrizations of convex shapes with bound constraints only.

RoofFloor(N): general convex polygons as the region between a concave roof
and a convex floor (the construction of Section 5 of Bogosel-Buttazzo-Oudet,
arXiv:2302.00603, for shapes with two axes of symmetry, without the
symmetry). After a similarity, a convex set has x-extent [0, 1] and is

    {(x, y): 0 <= x <= 1, g(x) <= y <= f(x)},   f concave, g convex.

On the grid x_j = (1 - cos(pi j/N))/2, j = 0..N (clustered at both ends,
where the boundary turns vertical), with the tents

    psi_l(x) = min(x / (4 x_l), (1 - x) / (4 (1 - x_l))),   l = 1..N-1,

the parameters z = (e0, e1, gamma, k_1..k_{N-1}, kappa_1..kappa_{N-1}),
n = 2N + 1, give

    f(x) = e0 (1 - x) + (e1 + gamma) x + sum_l k_l psi_l(x),
    g(x) = gamma x - sum_l kappa_l psi_l(x).

* Every point of the box is a convex polygon: k, kappa >= 0 make f concave and
  g convex; f - g is concave with f - g = e0 at x = 0 and e1 at x = 1, so
  e0, e1 >= 0 give f >= g. No other constraint is needed.
* The vertices (lower chain (x_j, g_j), j = 0..N, then upper chain (x_j, f_j),
  j = N..0; counter-clockwise) are linear in z, with fixed abscissae: shape
  functionals that are smooth in the vertices are smooth in z.
* Bounds: e0, e1 in [0, emax], gamma in [-gmax, gmax], k, kappa in [0, kmax]
  (defaults 1, 1, 4). k_l is the slope jump of f at x_l times 4 x_l (1 - x_l):
  about the turning angle for round shapes, at most 4 h for a set of height
  h. Rotated so that its diameter is horizontal, a convex set has h <= 1, so
  the roof and floor interpolating its boundary at the grid abscissae lie in
  the default box (from_polygon).
* Triangles are exact when, after a rotation, their middle vertex lies above a
  grid node; corners are sharp and edges can have any direction.

Typical use (a shape functional with gradients with respect to the vertices,
e.g. from bscvt.geometry):

    from bscvt import geometry
    from bscvt.shapes import RoofFloor

    class MyShapes(bscvt.Problem):
        def __init__(self, N=24):
            self.shape = RoofFloor(N)
            self.n = self.shape.n
            self.lb, self.ub = self.shape.bounds()
            self.box = (...)

        def F_and_jac(self, X):
            V = self.shape.vertices(X)                 # (M, 2N+2, 2)
            A, gA = geometry.area(V)                   # values, vertex gradients
            P, dP = self.shape.perimeter(X)            # exact, smooth in z
            dA = self.shape.chain(gA)                  # gradients with respect to z
            ...

        def sample(self, M, rng=None):
            return self.shape.sample(M, rng)
"""
import numpy as np


class RoofFloor:
    """Convex polygons with 2N + 2 vertices, n = 2N + 1 parameters in a box
    (see the module docstring)."""

    def __init__(self, N=24, emax=1.0, gmax=1.0, kmax=4.0):
        if N < 2:
            raise ValueError("N >= 2")
        self.N, self.n = int(N), 2 * int(N) + 1
        self.emax, self.gmax, self.kmax = float(emax), float(gmax), float(kmax)
        N = self.N
        self.x = (1 - np.cos(np.pi * np.arange(N + 1) / N)) / 2
        xl = self.x[1:-1]
        T = np.minimum(self.x[:, None] / (4 * xl), (1 - self.x[:, None]) / (4 * (1 - xl)))
        self.Bf = np.zeros((N + 1, self.n))              # roof:  f = Bf z
        self.Bg = np.zeros((N + 1, self.n))              # floor: g = Bg z
        self.Bf[:, 0], self.Bf[:, 1], self.Bf[:, 2] = 1 - self.x, self.x, self.x
        self.Bf[:, 3:N + 2] = T
        self.Bg[:, 2] = self.x
        self.Bg[:, N + 2:] = -T
        self.By = np.vstack([self.Bg, self.Bf[::-1]])    # y of the vertices = By z
        self.Vx = np.r_[self.x, self.x[::-1]]            # x of the vertices (fixed)

    # -- parameters ------------------------------------------------------------
    def bounds(self):
        """(lb, ub), arrays of length n."""
        m = 2 * (self.N - 1)
        lb = np.r_[0.0, 0.0, -self.gmax, np.zeros(m)]
        ub = np.r_[self.emax, self.emax, self.gmax, np.full(m, self.kmax)]
        return lb, ub

    # -- polygons ----------------------------------------------------------------
    def vertices(self, Z):
        """Vertices (M, 2N+2, 2), counter-clockwise, of the samples Z (M, n)
        (or (2N+2, 2) for a single parameter vector)."""
        Z = np.asarray(Z, float)
        single = Z.ndim == 1
        Z = np.atleast_2d(Z)
        V = np.stack([np.broadcast_to(self.Vx, (len(Z), len(self.Vx))), Z @ self.By.T], -1)
        return V[0] if single else V

    def chain(self, G):
        """Gradients with respect to z (M, n) from gradients with respect to
        the vertices G (M, 2N+2, 2) (only the y of the vertices depend on z)."""
        return np.asarray(G)[..., 1] @ self.By

    def perimeter(self, Z):
        """Perimeter (M,) and its gradient (M, n). The graph edges have
        horizontal length > 0 and the vertical sides have length e0, e1, so
        P is smooth on the box (unlike sums of |V_{i+1} - V_i| with vertices
        that coincide when e0 or e1 = 0)."""
        Z = np.atleast_2d(np.asarray(Z, float))
        dx = np.diff(self.x)
        P = Z[:, 0] + Z[:, 1]
        dP = np.zeros_like(Z)
        dP[:, :2] = 1.0
        for B in (self.Bf, self.Bg):
            DB = np.diff(B, axis=0)
            dy = Z @ DB.T
            L = np.sqrt(dx**2 + dy**2)
            P = P + L.sum(1)
            dP += (dy / L) @ DB
        return P, dP

    # -- conversions -------------------------------------------------------------
    def from_polygon(self, P):
        """Parameters of the convex polygon P (k, 2): rotated so that its
        diameter is horizontal and scaled to x-extent [0, 1]; roof and floor
        interpolate its boundary at the grid abscissae (exact for polygons
        whose vertices lie above grid nodes after this rotation); clipped to
        the box."""
        P = np.asarray(P, float)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        i, j = np.unravel_index(np.argmax(D), D.shape)
        d = (P[j] - P[i]) / D[i, j]
        R = np.array([[d[0], d[1]], [-d[1], d[0]]])
        Q = (P - P[i]) @ R.T / D[i, j]                    # diameter on [0, 1] x {0}
        g, f = _envelope(Q, self.x)
        f, g = f - g[0], g - g[0]
        x = self.x
        T = 4 * x[1:-1] * (1 - x[1:-1])
        sf, sg = np.diff(f) / np.diff(x), np.diff(g) / np.diff(x)
        z = np.r_[f[0] - g[0], f[-1] - g[-1], g[-1] - g[0],
                  (sf[:-1] - sf[1:]) * T, (sg[1:] - sg[:-1]) * T]
        lb, ub = self.bounds()
        return np.clip(z, lb, ub)

    def sample(self, M, rng=None, m=12):
        """M starting samples: convex hulls of m uniform random points in
        [-1, 1]^2, converted by from_polygon. (Uniform samples of the box are
        also admissible, but mostly elongated shapes.)"""
        from scipy.spatial import ConvexHull
        rng = np.random.default_rng(rng)
        out = []
        for _ in range(M):
            Q = rng.uniform(-1, 1, (m, 2))
            out.append(self.from_polygon(Q[ConvexHull(Q).vertices]))
        return np.array(out)


def _envelope(P, xs):
    """Lower and upper y of the convex polygon P at the abscissae xs."""
    lo, hi = np.full(len(xs), np.inf), np.full(len(xs), -np.inf)
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):
        a, b = min(x0, x1), max(x0, x1)
        m = (xs >= a - 1e-12) & (xs <= b + 1e-12)
        if not m.any():
            continue
        if b - a < 1e-14:                                 # vertical edge
            ys = np.c_[np.full(m.sum(), y0), np.full(m.sum(), y1)]
        else:
            t = np.clip((xs[m] - x0) / (x1 - x0), 0, 1)
            yy = y0 + t * (y1 - y0)
            ys = np.c_[yy, yy]
        lo[m] = np.minimum(lo[m], ys.min(1))
        hi[m] = np.maximum(hi[m], ys.max(1))
    return lo, hi

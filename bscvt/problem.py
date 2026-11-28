"""Problem interface: a map F : X -> R^2 on a box X = [lb, ub] in R^n.

To set up a new Blaschke-Santalo diagram, subclass Problem and implement
F (vectorized over samples) and preferably F_and_jac; or wrap plain
functions with FunctionProblem. Then call bscvt.run(problem).

    class MyProblem(Problem):
        n = 4
        lb, ub = 0.0, 1.0
        box = (-1, 2, -1, 2)            # optional bounding box D of F(X)

        def F(self, X):                 # X: (M, n) -> (M, 2)
            ...

        def F_and_jac(self, X):         # -> (M, 2), (M, 2, n); optional
            ...

Without F_and_jac, the Jacobian is approximated by central differences
(2n evaluations of F), which is fine for small n but slower and less accurate.
"""
import numpy as np


class Problem:
    """Base class. Subclasses set n, lb, ub (scalars or arrays of length n),
    optionally box = (x0, x1, y0, y1) and name, and implement F and/or
    F_and_jac."""
    n = None
    lb = 0.0
    ub = 1.0
    lincon = None          # optional (A, b): linear constraints A x <= b on every sample
    box = None
    name = "problem"
    fd_step = 1e-6

    # -- to be implemented -------------------------------------------------
    def F(self, X):
        if type(self).F_and_jac is Problem.F_and_jac:
            raise NotImplementedError("implement F or F_and_jac")
        return self.F_and_jac(X)[0]

    def F_and_jac(self, X):
        """Default: central finite differences of F."""
        X = np.asarray(X, float)
        Y = self.F(X)
        M, n = X.shape
        lb, ub = self.bounds()
        J = np.empty((M, Y.shape[1], n))
        for k in range(n):
            h = self.fd_step * max(1.0, ub[k] - lb[k])
            Xp = X.copy()
            Xm = X.copy()
            Xp[:, k] += h
            Xm[:, k] -= h
            J[:, :, k] = (self.F(Xp) - self.F(Xm)) / (2 * h)
        return Y, J

    # -- helpers -------------------------------------------------------------
    def bounds(self):
        lb = np.broadcast_to(np.asarray(self.lb, float), (self.n,)).copy()
        ub = np.broadcast_to(np.asarray(self.ub, float), (self.n,)).copy()
        return lb, ub

    def sample(self, M, rng=None):
        """Uniform random samples in X (override for other distributions);
        with linear constraints: hit-and-run samples (bscvt.feasible)."""
        if self.lincon is not None:
            from .feasible import Feasible
            return Feasible(self).sample(M, rng)
        rng = np.random.default_rng(rng)
        lb, ub = self.bounds()
        return lb + (ub - lb) * rng.random((M, self.n))

    def __repr__(self):
        return f"<{type(self).__name__} {self.name!r}: n={self.n}, box={self.box}>"


class FunctionProblem(Problem):
    """Problem from plain functions.

    F(X) -> (M, 2) for X of shape (M, n) (or F(x) -> (2,) with
    vectorized=False); jac(X) -> (M, 2, n) (or jac(x) -> (2, n)) is optional.
    """

    def __init__(self, F, n, lb=0.0, ub=1.0, jac=None, box=None,
                 vectorized=True, name="function", lincon=None):
        self._F, self._jac = F, jac
        self.lincon = lincon
        self.n, self.lb, self.ub, self.box = n, lb, ub, box
        self.vectorized, self.name = vectorized, name

    def F(self, X):
        X = np.asarray(X, float)
        if self.vectorized:
            return np.asarray(self._F(X), float)
        return np.array([self._F(x) for x in X], float)

    def F_and_jac(self, X):
        if self._jac is None:
            return Problem.F_and_jac(self, X)
        X = np.asarray(X, float)
        if self.vectorized:
            return self.F(X), np.asarray(self._jac(X), float)
        return self.F(X), np.array([self._jac(x) for x in X], float)


def check_jacobian(problem, M=5, h=1e-6, rng=0):
    """Max relative error between F_and_jac and central differences of F,
    at M random samples (away from the bounds)."""
    lb, ub = problem.bounds()
    rng = np.random.default_rng(rng)
    if problem.lincon is None:
        X = lb + (ub - lb) * (0.1 + 0.8 * rng.random((M, problem.n)))
    else:                                     # feasible, away from the constraints
        from .feasible import Feasible
        Fs = Feasible(problem)
        X = Fs.center + 0.8 * (Fs.sample(M, rng) - Fs.center)
    _, J = problem.F_and_jac(X)
    Jfd = np.empty_like(J)
    for k in range(problem.n):
        e = np.zeros(problem.n)
        e[k] = h * max(1.0, ub[k] - lb[k])
        Jfd[:, :, k] = (problem.F(X + e) - problem.F(X - e)) / (2 * e[k])
    scale = max(np.abs(Jfd).max(), 1e-300)
    return float(np.abs(J - Jfd).max() / scale)


def estimate_box(problem, M=20000, margin=0.25, rng=0, X=None):
    """Bounding box of the images of M random samples (and of X, if given),
    enlarged by `margin` times its size on each side.

    Random sampling usually under-estimates the diagram (that is the point of
    the method), hence the generous default margin; if images leave the box
    during the optimization, the box was too small.
    """
    Y = problem.F(problem.sample(M, rng))
    if X is not None:
        Y = np.vstack([Y, problem.F(np.asarray(X, float))])
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    lo, hi = Y.min(0), Y.max(0)
    size = np.maximum(hi - lo, 1e-12 * max(1.0, np.abs(Y).max()))
    lo, hi = lo - margin * size, hi + margin * size
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]))


class ScaledProblem(Problem):
    """Affine rescaling of the images: the box of `base` is mapped to [0, 1]^2.

    The CVT uses the Euclidean distance in the image plane, so it depends on
    the relative scaling of the two outputs; normalizing the bounding box
    makes both outputs equally important. to_original / from_original convert
    image coordinates.
    """

    def __init__(self, base, box):
        self.base = base
        self.original_box = tuple(float(b) for b in box)
        x0, x1, y0, y1 = self.original_box
        self._lo = np.array([x0, y0])
        self._size = np.array([x1 - x0, y1 - y0])
        self.n, self.lb, self.ub = base.n, base.lb, base.ub
        self.lincon = getattr(base, "lincon", None)
        self.box = (0.0, 1.0, 0.0, 1.0)
        self.name = getattr(base, "name", "problem") + " (normalized)"

    def F(self, X):
        return (self.base.F(X) - self._lo) / self._size

    def F_and_jac(self, X):
        Y, J = self.base.F_and_jac(X)
        return (Y - self._lo) / self._size, J / self._size[None, :, None]

    def sample(self, M, rng=None):
        return self.base.sample(M, rng)

    def set_level(self, k):
        if hasattr(self.base, "set_level"):
            self.base.set_level(k)

    def to_original(self, Y):
        return np.asarray(Y) * self._size + self._lo

    def from_original(self, Y):
        return (np.asarray(Y) - self._lo) / self._size

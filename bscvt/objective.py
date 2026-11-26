"""Variational CVT objective for Blaschke-Santalo diagrams (Algorithm 2).

H(x_1..x_M) = G(F(x_1), ..., F(x_M)),   dH/dx_i = DF(x_i)^T 2|V_i|(F(x_i) - c_i)
"""
import numpy as np
from .voronoi import clipped_voronoi


class CVTObjective:
    def __init__(self, problem, M, box=None):
        self.p = problem
        self.M = M
        self.n = problem.n
        self.box = box if box is not None else problem.box
        self.nfev = 0
        self._vcache = {}     # mirror flags between calls (native backend)

    def unpack(self, x):
        return x.reshape(self.M, self.n)

    def inside(self, Y):
        x0, x1, y0, y1 = self.box
        return bool(np.all(np.isfinite(Y)) and np.all(Y[:, 0] > x0)
                    and np.all(Y[:, 0] < x1) and np.all(Y[:, 1] > y0)
                    and np.all(Y[:, 1] < y1))

    def __call__(self, x):
        X = self.unpack(x)
        Y, J = self.p.F_and_jac(X)
        self.nfev += 1
        if not self.inside(Y):
            # images left the bounding box: reject (the line search backtracks)
            return np.inf, np.zeros_like(x)
        v = clipped_voronoi(Y, self.box, cache=self._vcache)
        gX = np.einsum("mkn,mk->mn", J, v["grad"])
        return v["G"], gX.ravel()

    def energy(self, x):
        return clipped_voronoi(self.p.F(self.unpack(x)), self.box)["G"]

    def info(self, x, cells=False):
        X = self.unpack(x)
        Y = self.p.F(X)
        v = clipped_voronoi(Y, self.box, return_cells=cells)
        v["Y"] = Y
        return v

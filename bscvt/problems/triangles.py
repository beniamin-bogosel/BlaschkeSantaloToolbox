"""Finsler-Hadwiger diagram for triangles.

Reference:
    B. Bogosel, Optimal Finsler-Hadwiger inequalities, arXiv:2508.06285, 2025.
    https://arxiv.org/abs/2508.06285

For a triangle with sides a, b, c and area S let
    Q = (a-b)^2 + (b-c)^2 + (c-a)^2,
    X = Q / (a+b+c)^2,   Y = 12 sqrt(3) S / (a+b+c)^2            (7)
(flat triangles allowed). The direct and reverse Finsler-Hadwiger
inequalities read Y <= 1 - 2X and Y >= 1 - 8X; Theorem 2 of the reference
shows that the diagram is exactly
    phi_-(X) <= Y <= phi_+(X)  for X in [0, 1/8],
    0        <= Y <= phi_+(X)  for X in [1/8, 1/2],
    phi_(+/-)(X) = sqrt(1 - 6X +/- 4 sqrt(2) X^(3/2)).

Parametrization. With the Ravi substitution a = y+z, b = z+x, c = x+y
(x, y, z >= 0), F is symmetric in (x, y, z) and scale invariant, so we may fix
the largest variable z = 1. To make F smooth up to the flat triangles
(xyz = 0, where sqrt(xyz) has an infinite derivative) we set x = u^2,
y = v^2 with (u, v) in [0, 1]^2:
    s = u^2 + v^2 + 1,
    X = ((x-y)^2 + (y-1)^2 + (1-x)^2) / (4 s^2),
    Y = 3 sqrt(3) u v sqrt(s) / s^2.
Every triangle (up to scaling and permutation of the sides) is obtained.
"""
import numpy as np

from ..problem import Problem

C3 = 3.0 * np.sqrt(3.0)


class FinslerHadwiger(Problem):
    n = 2
    lb, ub = 0.0, 1.0

    def __init__(self, box=(-0.1, 0.6, -0.1, 1.1)):
        self.box = box
        self.name = "Finsler-Hadwiger (Q/p^2, 12 sqrt3 S/p^2), arXiv:2508.06285"

    def F_and_jac(self, U):
        U = np.asarray(U, float)
        u, v = U[:, 0], U[:, 1]
        x, y = u * u, v * v
        s = x + y + 1.0
        N = (x - y) ** 2 + (y - 1.0) ** 2 + (1.0 - x) ** 2
        X = N / (4 * s ** 2)
        Y = C3 * u * v * s ** -1.5
        dXdx = 2 * (2 * x - y - 1) / (4 * s ** 2) - N / (2 * s ** 3)
        dXdy = 2 * (2 * y - x - 1) / (4 * s ** 2) - N / (2 * s ** 3)
        J = np.empty((len(U), 2, 2))
        J[:, 0, 0] = dXdx * 2 * u
        J[:, 0, 1] = dXdy * 2 * v
        J[:, 1, 0] = C3 * v * s ** -2.5 * (s - 3 * x)
        J[:, 1, 1] = C3 * u * s ** -2.5 * (s - 3 * y)
        return np.c_[X, Y], J

    def F(self, U):
        return self.F_and_jac(U)[0]

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def sides(U):
        """Triangle sides (a, b, c) (largest Ravi variable normalized to 1)."""
        U = np.asarray(U, float)
        x, y = U[:, 0] ** 2, U[:, 1] ** 2
        return np.c_[y + 1.0, 1.0 + x, x + y]

    @staticmethod
    def phi(X, sign):
        """phi_+ (sign=+1) and phi_- (sign=-1) of Theorem 2."""
        X = np.asarray(X, float)
        return np.sqrt(np.maximum(1 - 6 * X + sign * 4 * np.sqrt(2) * X ** 1.5, 0.0))

    @classmethod
    def exact_boundary(cls, n=400):
        """Closed polyline of the boundary of the diagram (Theorem 2)."""
        Xp = np.linspace(0.0, 0.5, n)
        Xm = np.linspace(0.0, 0.125, n // 4)
        upper = np.c_[Xp, cls.phi(Xp, +1)]
        segment = np.c_[np.linspace(0.5, 0.125, n // 4), np.zeros(n // 4)]
        lower = np.c_[Xm[::-1], cls.phi(Xm[::-1], -1)]
        return np.vstack([upper, segment, lower])

    @classmethod
    def inside(cls, Y, tol=1e-9):
        """Whether points (X, Y) lie in the exact diagram."""
        X, Yv = Y[:, 0], Y[:, 1]
        up = Yv <= cls.phi(X, +1) + tol
        low = np.where(X <= 0.125, Yv >= cls.phi(X, -1) - tol, Yv >= -tol)
        return (X >= -tol) & (X <= 0.5 + tol) & up & low

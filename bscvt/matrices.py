"""F(A) = (tr A, det A) on symmetric d x d matrices with entries in [-1, 1].

A sample is a vector of the d(d+1)/2 independent entries. The entry ordering
matches the MATLAB code (BSMatFun.m / BSMatJac.m) so that saved samples can be
reloaded:
    d=2: a11 a22 a12
    d=3: a11 a22 a33 a12 a13 a23
    d=4: a11 a22 a33 a44 a12 a23 a34 a13 a24 a14   (concatenated diagonals)
Other d use concatenated diagonals.
"""
import numpy as np

from .problem import Problem

BOXES = {2: (-2.5, 2.5, -2.5, 2.5),
         3: (-5.0, 5.0, -5.0, 5.0),
         4: (-6.0, 6.0, -20.0, 20.0)}


def entry_index(d):
    """List of (i, j) with i <= j giving the position of each parameter."""
    if d == 3:
        return [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    return [(i, i + k) for k in range(d) for i in range(d - k)]


def _det(A):
    """Determinants of a stack of k x k matrices (closed form for k <= 3)."""
    k = A.shape[-1]
    if k == 1:
        return A[..., 0, 0]
    if k == 2:
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    if k == 3:
        return (A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
                - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
                + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0]))
    return np.linalg.det(A)


class TrDet(Problem):
    """F(A) = (tr A, det A) on Sym_d([-1, 1]) (Section 3 of the paper)."""

    def __init__(self, d):
        self.d = d
        self.name = f"(tr, det) on Sym_{d}([-1,1])"
        self.n = d * (d + 1) // 2
        self.idx = entry_index(d)
        self.I = np.array([p[0] for p in self.idx])
        self.J = np.array([p[1] for p in self.idx])
        self.offdiag = self.I != self.J
        self.box = BOXES.get(d)
        self.lb, self.ub = -1.0, 1.0

    def matrices(self, X):
        """X: (M, n) -> (M, d, d) symmetric."""
        M = X.shape[0]
        A = np.zeros((M, self.d, self.d))
        A[:, self.I, self.J] = X
        A[:, self.J, self.I] = X
        return A

    def F(self, X):
        A = self.matrices(X)
        return np.c_[np.trace(A, axis1=1, axis2=2), _det(A)]

    def F_and_jac(self, X):
        """Returns Y (M,2) and Jacobian (M,2,n)."""
        A = self.matrices(X)
        M, d = X.shape[0], self.d
        Y = np.c_[np.trace(A, axis1=1, axis2=2), _det(A)]
        Jac = np.zeros((M, 2, self.n))
        Jac[:, 0, ~self.offdiag] = 1.0
        # d det / d a_ij = cofactor C_ij  (cofactor matrix is symmetric)
        rows = np.arange(d)
        for k, (i, j) in enumerate(self.idx):
            if d == 1:
                cof = np.ones(M)
            else:
                sub = A[:, rows != i][:, :, rows != j]
                cof = (-1) ** (i + j) * _det(sub)
            Jac[:, 1, k] = cof * (2.0 if i != j else 1.0)
        return Y, Jac

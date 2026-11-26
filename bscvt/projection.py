"""Small per-sample subproblems, solved for all samples at once.

project(problem, X0, C):  problem (2.7)
    min_{x in X}  1/2 |F(x) - c|^2 + 1/2 eps^2 |x - x_c|^2
  for every row of X0 / C simultaneously, with a vectorized bounded
  Levenberg-Marquardt method (x_c = centre of the box; the small Tikhonov term
  selects a well-defined, central solution when F(x) = c has many solutions,
  in the spirit of the regularized residual of MoveCenter4 in the MATLAB code).

recenter(problem, X):  problem (4.1)
    min |x - x_c|_p   s.t.  F(x) = F(x0),  x in X
  solved sample by sample with SLSQP; a sample is only replaced if the
  constraint is satisfied to high accuracy and the max-norm decreased.
"""
import numpy as np
from scipy.optimize import minimize


def _bounds(problem, n):
    lb = np.broadcast_to(np.asarray(problem.lb, float), (n,))
    ub = np.broadcast_to(np.asarray(problem.ub, float), (n,))
    return lb, ub


def project(problem, X0, C, eps=1e-3, maxit=100, tol=1e-14, return_info=False):
    X = np.array(X0, dtype=float, copy=True)
    C = np.asarray(C, dtype=float)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    xc = 0.5 * (lb + ub)
    X = np.clip(X, lb, ub)
    eps2 = eps * eps
    I = np.eye(n)

    def evaluate(X):
        Y, J = problem.F_and_jac(X)
        r = Y - C
        f = 0.5 * np.sum(r * r, 1) + 0.5 * eps2 * np.sum((X - xc) ** 2, 1)
        return r, J, f

    r, J, f = evaluate(X)
    lam = np.full(M, 1e-3)
    done = np.zeros(M, bool)
    for it in range(maxit):
        g = np.einsum("mkn,mk->mn", J, r) + eps2 * (X - xc)
        fix = ((X <= lb) & (g > 0)) | ((X >= ub) & (g < 0))
        pg = np.where(fix, 0.0, g)
        done |= np.abs(pg).max(1) <= tol
        if done.all():
            break
        H = np.einsum("mkn,mkl->mnl", J, J) + (eps2 + lam)[:, None, None] * I
        # remove fixed variables from the system
        H = np.where(fix[:, :, None] | fix[:, None, :], 0.0, H)
        H[:, np.arange(n), np.arange(n)] += fix
        dx = -np.linalg.solve(H, pg[..., None])[..., 0]
        Xn = np.clip(X + dx, lb, ub)
        rn, Jn, fn = evaluate(Xn)
        acc = (fn < f) & ~done
        X[acc], r[acc], J[acc], f[acc] = Xn[acc], rn[acc], Jn[acc], fn[acc]
        lam = np.where(acc, np.maximum(lam * 0.3, 1e-12), lam * 10.0)
        done |= lam > 1e12
    if return_info:
        return X, dict(residual=np.sqrt(np.sum(r * r, 1)), iterations=it + 1)
    return X


def recenter(problem, X, p=10, tol=1e-10, maxiter=200):
    """Move samples inside X along the level sets of F (problem (4.1))."""
    X = np.asarray(X, float)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    xc = 0.5 * (lb + ub)
    hw = 0.5 * (ub - lb)
    out = X.copy()
    moved = np.zeros(M, bool)

    def obj(x):
        z = (x - xc) / hw
        s = np.sum(z ** p)
        return s ** (1.0 / p), (z ** (p - 1)) * s ** (1.0 / p - 1.0) / hw

    for i in range(M):
        x0 = X[i]
        y0 = problem.F(x0[None])[0]
        cons = dict(type="eq",
                    fun=lambda x: problem.F(x[None])[0] - y0,
                    jac=lambda x: problem.F_and_jac(x[None])[1][0])
        try:
            r = minimize(obj, x0, jac=True, method="SLSQP", constraints=[cons],
                         bounds=list(zip(lb, ub)),
                         options=dict(maxiter=maxiter, ftol=1e-12))
        except (ValueError, np.linalg.LinAlgError):
            continue
        x = np.clip(r.x, lb, ub)
        if (np.linalg.norm(problem.F(x[None])[0] - y0) <= tol
                and np.max(np.abs((x - xc) / hw)) < np.max(np.abs((x0 - xc) / hw)) - 1e-12):
            out[i] = x
            moved[i] = True
    return out, moved

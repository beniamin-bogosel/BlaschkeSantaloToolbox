"""Small per-sample subproblems, solved for all samples at once.

project(problem, X0, C):  problem (2.7)
    min_{x in X}  1/2 |F(x) - c|^2 + 1/2 eps^2 |x - x_c|^2
  for every row of X0 / C simultaneously, with a vectorized bounded
  Levenberg-Marquardt method (x_c = centre of the box; the small Tikhonov term
  selects a well-defined, central solution when F(x) = c has many solutions,
  in the spirit of the regularized residual of MoveCenter4 in the MATLAB code).

recenter(problem, X):  problem (4.1)
    min |x - x_c|_p   s.t.  F(x) = F(x0),  x in X
  solved sample by sample with SLSQP. Default p = inf (exact max-norm,
  epigraph form); the paper uses the smooth p = 10 version, whose minimizer can
  keep max_j |x_j| close to 1 when several entries are near the bounds.
  A sample is only replaced if the constraint is satisfied to high accuracy and
  the max-norm decreased.
"""
import numpy as np
from scipy.optimize import minimize


def _bounds(problem, n):
    lb = np.broadcast_to(np.asarray(problem.lb, float), (n,))
    ub = np.broadcast_to(np.asarray(problem.ub, float), (n,))
    return lb, ub


def project(problem, X0, C, eps=1e-3, maxit=100, gtol=1e-14, ftol=1e-12,
            xtol=1e-13, return_info=False):
    """Solve (2.7) for every row of X0 (start) / C (target).

    Vectorized bounded Levenberg-Marquardt; only the samples that have not
    converged are evaluated. A sample stops when its projected gradient is
    below gtol, an accepted step decreases the objective by less than
    ftol * f (relative) or moves it by less than xtol, or the damping
    parameter explodes.
    """
    X = np.array(X0, dtype=float, copy=True)
    C = np.asarray(C, dtype=float)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    xc = 0.5 * (lb + ub)
    X = np.clip(X, lb, ub)
    eps2 = eps * eps
    I = np.eye(n)
    diag = np.arange(n)

    def evaluate(Xs, Cs):
        Y, J = problem.F_and_jac(Xs)
        r = Y - Cs
        f = 0.5 * np.sum(r * r, 1) + 0.5 * eps2 * np.sum((Xs - xc) ** 2, 1)
        return r, J, f

    r, J, f = evaluate(X, C)
    lam = np.full(M, 1e-3)
    act = np.arange(M)
    nit = 0
    while act.size and nit < maxit:
        nit += 1
        Xa, ra, Ja, fa, la = X[act], r[act], J[act], f[act], lam[act]
        g = np.einsum("mkn,mk->mn", Ja, ra) + eps2 * (Xa - xc)
        fix = ((Xa <= lb) & (g > 0)) | ((Xa >= ub) & (g < 0))
        pg = np.where(fix, 0.0, g)
        conv = np.abs(pg).max(1) <= gtol
        H = np.einsum("mkn,mkl->mnl", Ja, Ja) + (eps2 + la)[:, None, None] * I
        H = np.where(fix[:, :, None] | fix[:, None, :], 0.0, H)
        H[:, diag, diag] += fix
        dx = -np.linalg.solve(H, pg[..., None])[..., 0]
        Xn = np.clip(Xa + dx, lb, ub)
        rn, Jn, fn = evaluate(Xn, C[act])
        acc = (fn < fa) & ~conv
        ia = act[acc]
        X[ia], r[ia], J[ia], f[ia] = Xn[acc], rn[acc], Jn[acc], fn[acc]
        lam[act] = np.where(acc, np.maximum(la * 0.3, 1e-12), la * 10.0)
        small = acc & (((fa - fn) <= ftol * fa)
                       | (np.abs(Xn - Xa).max(1) <= xtol))
        stop = conv | small | (lam[act] > 1e10)
        act = act[~stop]
    if return_info:
        return X, dict(residual=np.sqrt(np.sum(r * r, 1)), iterations=nit,
                       unconverged=int(act.size))
    return X


def _recenter_one_p(problem, x0, y0, lb, ub, xc, hw, p, maxiter):
    def obj(x):
        z = (x - xc) / hw
        s = np.sum(z ** p)
        return s ** (1.0 / p), (z ** (p - 1)) * s ** (1.0 / p - 1.0) / hw

    cons = dict(type="eq",
                fun=lambda x: problem.F(x[None])[0] - y0,
                jac=lambda x: problem.F_and_jac(x[None])[1][0])
    r = minimize(obj, x0, jac=True, method="SLSQP", constraints=[cons],
                 bounds=list(zip(lb, ub)), options=dict(maxiter=maxiter, ftol=1e-12))
    return r.x


def _recenter_one_inf(problem, x0, y0, lb, ub, xc, hw, maxiter):
    """min t  s.t.  -t <= (x_j - xc_j)/hw_j <= t,  F(x) = y0,  lb <= x <= ub."""
    n = len(x0)
    I = np.diag(1.0 / hw)
    one = np.ones((n, 1))
    z0 = np.r_[x0, np.max(np.abs((x0 - xc) / hw))]
    cons = [dict(type="eq",
                 fun=lambda z: problem.F(z[None, :n])[0] - y0,
                 jac=lambda z: np.c_[problem.F_and_jac(z[None, :n])[1][0], np.zeros(2)]),
            dict(type="ineq",
                 fun=lambda z: np.r_[z[n] - (z[:n] - xc) / hw, z[n] + (z[:n] - xc) / hw],
                 jac=lambda z: np.r_[np.c_[-I, one], np.c_[I, one]])]
    e = np.r_[np.zeros(n), 1.0]
    r = minimize(lambda z: (z[n], e), z0, jac=True, method="SLSQP",
                 constraints=cons, bounds=list(zip(lb, ub)) + [(0.0, 1.0)],
                 options=dict(maxiter=maxiter, ftol=1e-12))
    return r.x[:n]


def recenter(problem, X, p=np.inf, tol=1e-10, maxiter=200):
    """Move samples towards the centre of X along the level sets of F (4.1).

    p = inf (default): exact max-norm problem in epigraph form; p finite:
    the smooth p-norm objective of the paper/MATLAB code (p = 10 there).
    Returns (Xnew, moved) where moved marks the replaced samples.
    """
    X = np.asarray(X, float)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    xc = 0.5 * (lb + ub)
    hw = 0.5 * (ub - lb)
    out = X.copy()
    moved = np.zeros(M, bool)
    Y = problem.F(X)
    for i in range(M):
        try:
            if np.isinf(p):
                x = _recenter_one_inf(problem, X[i], Y[i], lb, ub, xc, hw, maxiter)
            else:
                x = _recenter_one_p(problem, X[i], Y[i], lb, ub, xc, hw, p, maxiter)
        except (ValueError, np.linalg.LinAlgError):
            continue
        x = np.clip(x, lb, ub)
        if (np.linalg.norm(problem.F(x[None])[0] - Y[i]) <= tol
                and np.max(np.abs((x - xc) / hw))
                < np.max(np.abs((X[i] - xc) / hw)) - 1e-12):
            out[i] = x
            moved[i] = True
    return out, moved

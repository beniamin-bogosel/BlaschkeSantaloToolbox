"""active_set_lbfgs_lin: block-separable linear inequality constraints."""
import numpy as np
import pytest
from scipy.optimize import minimize

from bscvt.feasible import qp
from bscvt.optim import active_set_lbfgs, active_set_lbfgs_lin


def support_matrix(N):
    h = 2 * np.pi / N
    C = -2 * np.cos(h) * np.eye(N)
    i = np.arange(N)
    C[i, (i + 1) % N] += 1
    C[i, (i - 1) % N] += 1
    return C


def box_rows(n, lo, hi):
    I = np.eye(n)
    return np.vstack([I, -I]), np.r_[np.full(n, hi), np.full(n, -lo)]


@pytest.mark.parametrize("seed", range(4))
def test_separable_qp_matches_blockwise_qp(seed):
    rng = np.random.default_rng(seed)
    M, n, q = 5, 6, 10
    A = rng.standard_normal((q, n))
    Gb, hb = box_rows(n, -1.0, 1.0)
    G = np.vstack([A, Gb])
    h = np.r_[rng.random(q), hb]                         # X = 0 feasible
    Hs = [(lambda B: B @ B.T + 0.1 * np.eye(n))(rng.standard_normal((n, n))) for _ in range(M)]
    cs = rng.standard_normal((M, n)) * 3

    def fun(x):
        X = x.reshape(M, n)
        f = sum(0.5 * X[i] @ Hs[i] @ X[i] + cs[i] @ X[i] for i in range(M))
        g = np.array([Hs[i] @ X[i] + cs[i] for i in range(M)])
        return f, g.ravel()
    r = active_set_lbfgs_lin(fun, np.zeros((M, n)), G, h, maxiter=2000, gtol=1e-9)
    X = r["x"].reshape(M, n)
    assert np.all(X @ G.T <= h + 1e-10)
    for i in range(M):
        xi = qp(Hs[i], cs[i], G, h, np.zeros(n))[0]
        assert np.allclose(X[i], xi, atol=1e-6)


def test_coupled_nonlinear_matches_slsqp():
    rng = np.random.default_rng(7)
    M, n = 3, 4
    A = rng.standard_normal((5, n))
    Gb, hb = box_rows(n, -1.0, 1.0)
    G = np.vstack([A, Gb])
    h = np.r_[0.3 + rng.random(5), hb]
    z = rng.standard_normal(n) * 2
    c = rng.standard_normal((M, n))

    def fun(x):
        X = x.reshape(M, n)
        S = X.sum(0) - z
        f = 0.5 * S @ S + np.sum(c * X) + 0.25 * np.sum(X ** 4)
        g = S[None, :] + c + X ** 3
        return f, g.ravel()
    r = active_set_lbfgs_lin(fun, np.zeros((M, n)), G, h, maxiter=3000, gtol=1e-9)
    Gfull = np.kron(np.eye(M), G)
    hfull = np.tile(h, M)
    s = minimize(fun, np.zeros(M * n), jac=True, method="SLSQP",
                 constraints=[dict(type="ineq", fun=lambda x: hfull - Gfull @ x, jac=lambda x: -Gfull)],
                 options=dict(ftol=1e-14, maxiter=1000))
    assert np.all(r["x"].reshape(M, n) @ G.T <= h + 1e-10)
    assert r["f"] <= s.fun + 1e-8 * max(1, abs(s.fun))
    assert np.allclose(r["x"], s.x, atol=1e-4)


def test_degenerate_support_constraints():
    # projection of points onto the support-function cone (many active
    # constraints at corners), as a minimization problem
    N = 24
    C = support_matrix(N)
    Gb, hb = box_rows(N, 0.0, 1.0)
    G = np.vstack([-C, Gb])
    h = np.r_[np.zeros(N), hb]
    rng = np.random.default_rng(3)
    Ytar = rng.uniform(-0.5, 1.5, (4, N))
    X0 = np.full((4, N), 0.5)

    def fun(x):
        X = x.reshape(4, N)
        return 0.5 * np.sum((X - Ytar) ** 2), (X - Ytar).ravel()
    r = active_set_lbfgs_lin(fun, X0, G, h, maxiter=5000, gtol=1e-10)
    X = r["x"].reshape(4, N)
    for i in range(4):
        xi = qp(np.eye(N), -Ytar[i], G, h, X0[i])[0]
        assert np.allclose(X[i], xi, atol=1e-6)


def test_box_only_agrees_with_active_set_lbfgs():
    rng = np.random.default_rng(5)
    M, n = 4, 5
    c = rng.standard_normal((M, n)) * 2

    def fun(x):
        X = x.reshape(M, n)
        f = np.sum(np.cosh(X) + c * X) + 0.5 * np.sum(X.sum(0) ** 2)
        g = np.sinh(X) + c + X.sum(0)[None, :]
        return f, g.ravel()
    Gb, hb = box_rows(n, -0.5, 0.5)
    r1 = active_set_lbfgs_lin(fun, np.zeros((M, n)), Gb, hb, maxiter=2000, gtol=1e-10)
    r2 = active_set_lbfgs(fun, np.zeros(M * n), -0.5, 0.5, maxiter=2000, gtol=1e-10)
    assert abs(r1["f"] - r2["f"]) < 1e-9 * max(1, abs(r2["f"]))
    assert np.allclose(r1["x"], r2["x"], atol=1e-5)

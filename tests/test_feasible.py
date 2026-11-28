"""Feasible sets (bscvt/feasible.py): QP solver, projection, steps, sampling."""
import numpy as np
import pytest
from scipy.optimize import minimize

from bscvt.feasible import Feasible, qp
from bscvt.problem import FunctionProblem


def support_matrix(N):
    h = 2 * np.pi / N
    C = -2 * np.cos(h) * np.eye(N)
    i = np.arange(N)
    C[i, (i + 1) % N] += 1
    C[i, (i - 1) % N] += 1
    return C


def slsqp(H, g, G, h, x0):
    r = minimize(lambda x: (0.5 * x @ H @ x + g @ x, H @ x + g), x0, jac=True, method="SLSQP",
                 constraints=[dict(type="ineq", fun=lambda x: h - G @ x, jac=lambda x: -G)],
                 options=dict(ftol=1e-14, maxiter=500))
    return r.x


@pytest.mark.parametrize("seed", range(6))
def test_qp_matches_slsqp(seed):
    rng = np.random.default_rng(seed)
    n, m = 8, 20
    B = rng.standard_normal((n, n))
    H = B @ B.T + 0.1 * np.eye(n)
    g = rng.standard_normal(n) * 5
    G = rng.standard_normal((m, n))
    h = rng.random(m)                                   # x0 = 0 feasible
    x, W, lam, _ = qp(H, g, G, h, np.zeros(n))
    assert np.all(G @ x <= h + 1e-10)
    xs = slsqp(H, g, G, h, np.zeros(n))
    f = lambda z: 0.5 * z @ H @ z + g @ z               # noqa: E731
    assert f(x) <= f(xs) + 1e-9 * max(1, abs(f(xs)))
    assert np.all(lam >= -1e-10)
    # KKT: H x + g + G_W' lam = 0
    assert np.allclose(H @ x + g + G[W].T @ lam, 0, atol=1e-8)


def test_projection_on_degenerate_support_cone():
    # support-function convexity constraints: many active at corners
    N = 24
    C = support_matrix(N)
    p = FunctionProblem(lambda X: X[:, :2], n=N, lb=0.0, ub=1.0)
    p.lincon = (-C, np.zeros(N))
    F = Feasible(p)
    rng = np.random.default_rng(0)
    Y = rng.uniform(-0.5, 1.5, (20, N))
    Z = F.project(Y)
    assert F.contains(Z, tol=1e-9).all()
    G, h = F._Gh()
    for y, z in zip(Y[:5], Z[:5]):
        zs = slsqp(np.eye(N), -y, G, h, F.center)
        assert 0.5 * np.sum((z - y) ** 2) <= 0.5 * np.sum((zs - y) ** 2) + 1e-9
    # a triangle's support function (exactly on the constraints) is a fixed point
    th = 2 * np.pi * np.arange(N) / N
    V = np.array([[0.3, 0.2], [0.8, 0.3], [0.4, 0.7]])
    q = ((V - [0.5, 0.4]) @ np.c_[np.cos(th), np.sin(th)].T).max(0) + 0.1
    assert F.contains(q[None]).all()
    assert np.array_equal(F.project(q[None])[0], q)


def test_max_step_and_center():
    N = 12
    p = FunctionProblem(lambda X: X[:, :2], n=N, lb=0.0, ub=1.0)
    p.lincon = (-support_matrix(N), np.zeros(N))
    F = Feasible(p)
    c = F.center
    assert F.contains(c[None]).all() and (support_matrix(N) @ c).min() > 0
    rng = np.random.default_rng(1)
    X = F.sample(30, rng)
    D = rng.standard_normal(X.shape)
    t = F.max_step(X, D)
    assert F.contains(X + t[:, None] * D, tol=1e-9).all()
    hit = t < 1
    assert not F.contains(X[hit] + 1.01 * t[hit, None] * D[hit], tol=0).any()


def test_sampling_feasible_and_spread():
    N = 16
    p = FunctionProblem(lambda X: X[:, :2], n=N, lb=0.0, ub=1.0)
    p.lincon = (-support_matrix(N), np.zeros(N))
    X = Feasible(p).sample(200, rng=2)
    assert Feasible(p).contains(X).all()
    assert np.ptp(X, axis=0).min() > 0.1                # not stuck at the centre


def test_no_lincon_is_the_box():
    p = FunctionProblem(lambda X: X[:, :2], n=5, lb=-1.0, ub=2.0)
    F = Feasible(p)
    rng = np.random.default_rng(3)
    Y = rng.uniform(-3, 4, (10, 5))
    assert np.array_equal(F.project(Y), np.clip(Y, -1.0, 2.0))
    assert np.array_equal(F.sample(7, rng=4), p.sample(7, rng=4))


def test_qp_ill_conditioned_degenerate_case():
    # captured from a linearized Lloyd step (support function, N = 48):
    # H = J'J + 1e-8 |J|^2 I (cond ~ 1e8), solution at a degenerate vertex.
    # Before the fix: dependent rows entered the working set, the iteration
    # cap was reached and the result violated the constraints by 4e-5.
    import os
    c = np.load(os.path.join(os.path.dirname(__file__), "data", "qp_illconditioned_support48.npz"))
    H, g, G, h = c["H"], c["g"], c["G"], c["h"]
    x, W, lam, it = qp(H, g, G, h, c["x0"])
    assert np.all(G @ x <= h + 1e-12)
    assert it < 200 and np.linalg.matrix_rank(G[W]) == len(W)
    assert lam.min() >= 0
    assert np.abs(H @ x + g + G[W].T @ lam).max() <= 1e-6 * np.abs(g).max()


def test_qp_stops_on_round_off_steps():
    # captured (support function, N = 48, cond(H) ~ 1e8, |g| ~ 1e-6): the KKT
    # steps are round-off (~5e-11), above the absolute step tolerance; before
    # the fix qp took full noise steps up to the iteration cap (1970).
    import os
    c = np.load(os.path.join(os.path.dirname(__file__), "data", "qp_stall_support48.npz"))
    H, g, G, h = c["H"], c["g"], c["G"], c["h"]
    x, W, lam, it = qp(H, g, G, h, c["x0"])
    assert it < 50 and np.all(G @ x <= h + 1e-12) and lam.min() >= 0
    assert np.abs(H @ x + g + G[W].T @ lam).max() <= 1e-8 * np.abs(g).max()

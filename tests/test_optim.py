import numpy as np
import pytest
from scipy.optimize import minimize, rosen, rosen_der

from bscvt import CVTObjective, TrDet, active_set_lbfgs


def test_bound_constrained_quadratic():
    # f = 1/2 (x-c)^T Q (x-c), solution compared with scipy L-BFGS-B
    rng = np.random.default_rng(0)
    n = 50
    B = rng.standard_normal((n, n))
    Q = B @ B.T / n + np.eye(n)
    c = 3 * rng.standard_normal(n)
    fun = lambda x: (0.5 * (x - c) @ Q @ (x - c), Q @ (x - c))
    r = active_set_lbfgs(fun, np.zeros(n), -1.0, 1.0, maxiter=2000, gtol=1e-10)
    ref = minimize(fun, np.zeros(n), jac=True, method="L-BFGS-B",
                   bounds=[(-1, 1)] * n, options=dict(ftol=1e-15, gtol=1e-12))
    assert r["f"] == pytest.approx(ref.fun, rel=1e-8)
    assert np.allclose(r["x"], ref.x, atol=1e-5)
    assert np.all(np.abs(r["x"]) <= 1)


def test_rosenbrock_with_active_bound():
    fun = lambda x: (rosen(x), rosen_der(x))
    n = 10
    ub = np.full(n, 2.0)
    ub[0] = 0.5                      # unconstrained minimizer (1,...,1) cut off
    r = active_set_lbfgs(fun, np.zeros(n), -2.0, ub, maxiter=5000, gtol=1e-9)
    ref = minimize(fun, np.zeros(n), jac=True, method="L-BFGS-B",
                   bounds=list(zip([-2.0] * n, ub)),
                   options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
    assert r["x"][0] == pytest.approx(0.5)
    assert r["f"] == pytest.approx(ref.fun, rel=1e-6, abs=1e-10)


def test_cvt_energy_decreases_and_stays_feasible():
    p = TrDet(2)
    M = 40
    obj = CVTObjective(p, M)
    x0 = np.random.default_rng(1).uniform(-1, 1, M * p.n)
    r = active_set_lbfgs(obj, x0, -1.0, 1.0, maxiter=100)
    assert r["f"] < obj.energy(x0)
    assert np.all(np.diff(r["history"][:, 1]) <= 1e-12)   # monotone
    assert np.all(np.abs(r["x"]) <= 1)

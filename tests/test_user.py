"""UserFunction: the link between a per-sample user function and the toolbox."""
import numpy as np
import pytest

import bscvt


def f_sum_prod(x):
    """(x1 + x2 + x3, x1 x2 x3) with its Jacobian (module level: picklable)."""
    y = np.array([x.sum(), x.prod()])
    J = np.vstack([np.ones(3), x.prod() / np.where(x == 0, 1, x)])
    return y, J


def f_values_only(x):
    return np.array([x.sum(), x.prod()])


def f_failing(x):
    if x[0] > 0.8:
        raise RuntimeError("solver did not converge")
    if x[0] < 0.1:
        return np.array([np.nan, 0.0]), np.zeros((2, 3))
    return f_sum_prod(x)


def test_batch_values_and_cache():
    p = bscvt.UserFunction(f_sum_prod, n=3)
    X = np.random.default_rng(0).uniform(0.2, 0.9, (50, 3))
    Y, J = p.F_and_jac(X)
    assert np.allclose(Y, np.c_[X.sum(1), X.prod(1)])
    assert p.stats["evaluations"] == 50 and p.stats["batches"] == 1
    Y2 = p.F(X)                                   # all from the cache
    assert np.array_equal(Y, Y2)
    assert p.stats["evaluations"] == 50 and p.stats["cache_hits"] == 50


def test_values_only_uses_finite_differences():
    p = bscvt.UserFunction(f_values_only, n=3, jac=False)
    X = np.random.default_rng(1).uniform(0.2, 0.9, (4, 3))
    _, J = p.F_and_jac(X)
    _, Jex = bscvt.UserFunction(f_sum_prod, n=3).F_and_jac(X)
    assert np.allclose(J, Jex, atol=1e-7)


def test_failures_become_nan_and_are_logged():
    p = bscvt.UserFunction(f_failing, n=3)
    X = np.array([[0.5, 0.5, 0.5], [0.9, 0.5, 0.5], [0.05, 0.5, 0.5]])
    Y, J = p.F_and_jac(X)
    assert np.all(np.isfinite(Y[0])) and np.all(np.isnan(Y[1:]))
    assert p.stats["failures"] == 2 and len(p.failure_log) == 2
    assert "did not converge" in p.failure_log[0][1]


def test_process_pool_matches_serial():
    X = np.random.default_rng(2).uniform(0.2, 0.9, (40, 3))
    with bscvt.UserFunction(f_sum_prod, n=3, n_jobs=2, serial_below=1) as p:
        Yp, Jp = p.F_and_jac(X)
    Ys, Js = bscvt.UserFunction(f_sum_prod, n=3).F_and_jac(X)
    assert np.array_equal(Yp, Ys) and np.array_equal(Jp, Js)


def test_diagnose_reports():
    p = bscvt.UserFunction(f_sum_prod, n=3)
    rep = bscvt.diagnose(p, verbose=False)
    assert rep["shapes_ok"] and rep["finite"]
    assert rep["jacobian_rel_error"] < 1e-6
    assert rep["nonsmoothness"] < 1e-3


def test_run_with_failing_user_function():
    p = bscvt.UserFunction(f_failing, n=3, box=(0.0, 3.0, -0.2, 1.0))
    sampler_X0 = np.random.default_rng(3).uniform(0.15, 0.75, (12, 3))
    res = bscvt.run(p, X0=sampler_X0, nref=1, lloyd_iters=5, alg2_iters=50, verbose=0)
    assert np.all(np.isfinite(res.Y))
    assert len(res.stages) == 2


def test_unpicklable_function_falls_back_to_serial(monkeypatch):
    def unexpected_pool(*args, **kwargs):
        pytest.fail("an unpicklable function must fall back before starting the pool")

    monkeypatch.setattr(bscvt.user, "ProcessPoolExecutor", unexpected_pool)
    p = bscvt.UserFunction(lambda x: f_sum_prod(x), n=3, n_jobs=2, serial_below=1)
    X = np.random.default_rng(4).uniform(0.2, 0.9, (10, 3))
    with pytest.warns(RuntimeWarning, match="falling back"):
        Y, _ = p.F_and_jac(X)
    assert np.allclose(Y, np.c_[X.sum(1), X.prod(1)]) and p.n_jobs == 1


def f_maxmin(x, s=None):
    """(min x / max x, mean x / max x); s: exponent of the power means that
    replace max and min (None: exact). Module level: picklable."""
    if s is None:
        mx, mn = x.max(), x.min()
        gmx = (x == mx).astype(float)
        gmn = (x == mn).astype(float)
    else:
        mx = (x ** s).sum() ** (1 / s)
        gmx = (x / mx) ** (s - 1)
        mn = (x ** -s).sum() ** (-1 / s)
        gmn = (x / mn) ** (-s - 1)
    y = np.array([mn / mx, x.mean() / mx])
    J = np.vstack([gmn / mx - mn / mx ** 2 * gmx,
                   1 / (len(x) * mx) - x.mean() / mx ** 2 * gmx])
    return y, J


def test_smoothing_schedule_and_exact_final_images():
    n = 6
    p = bscvt.UserFunction(f_maxmin, n=n, lb=0.1, ub=1.0, box=(0.0, 1.05, 0.1, 1.0),
                           smoothing=[20, 80])
    X = np.random.default_rng(5).uniform(0.1, 1, (8, n))
    assert p.s == 20
    Y20 = p.F(X)
    p.set_level(3)                               # beyond the schedule: last value
    assert p.s == 80
    p.set_level(None)
    Yex = p.F(X)
    assert np.allclose(Yex, [f_maxmin(x)[0] for x in X])
    assert not np.allclose(Y20, Yex)             # cache keyed by the parameter
    res = bscvt.run(p, M0=12, nref=1, seed=0, verbose=0, lloyd_iters=5, alg2_iters=30,
                    strategy="standard")
    assert p.s is None and res.params["smoothing"] == [20.0, 80.0]
    assert np.allclose(res.Y, [f_maxmin(x)[0] for x in res.X])
    assert np.isfinite(res.energy) and "energy_smoothed" in res.stages[-1]


def test_no_smoothing_calls_f_with_one_argument():
    p = bscvt.UserFunction(f_sum_prod, n=3)
    p.set_level(2)                               # no-op without a schedule
    Y, _ = p.F_and_jac(np.full((2, 3), 0.5))
    assert np.allclose(Y, [[1.5, 0.125]] * 2)

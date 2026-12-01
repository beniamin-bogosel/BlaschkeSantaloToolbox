import numpy as np
import pytest

import bscvt
from bscvt import FunctionProblem, Problem, Result, check_jacobian, estimate_box
from bscvt.problems import ConvexShapes, FinslerHadwiger, TrDet


class SumProd(Problem):
    """F(x) = (x1 + x2 + x3, x1 x2 x3) on [0, 1]^3, Jacobian by finite differences."""
    n = 3
    name = "sum-prod"

    def F(self, X):
        return np.c_[X.sum(1), X.prod(1)]


def test_problem_finite_difference_jacobian():
    p = SumProd()
    X = np.random.default_rng(0).random((4, 3))
    _, J = p.F_and_jac(X)
    exact = np.stack([np.ones((4, 3)), X.prod(1)[:, None] / X], axis=1)
    assert np.allclose(J, exact, atol=1e-8)


def test_function_problem_vectorized_and_not():
    f = lambda X: np.c_[X[:, 0] + X[:, 1], X[:, 0] * X[:, 1]]
    jac = lambda X: np.stack([np.ones_like(X), X[:, ::-1]], axis=1)
    p1 = FunctionProblem(f, n=2, jac=jac)
    p2 = FunctionProblem(lambda x: (x[0] + x[1], x[0] * x[1]), n=2, vectorized=False)
    X = np.random.default_rng(1).random((5, 2))
    assert np.allclose(p1.F(X), p2.F(X))
    assert np.allclose(p1.F_and_jac(X)[1], p2.F_and_jac(X)[1], atol=1e-8)
    assert check_jacobian(p1) < 1e-8


@pytest.mark.parametrize("p", [TrDet(2), TrDet(4), ConvexShapes(12), FinslerHadwiger()])
def test_example_jacobians(p):
    assert check_jacobian(p) < 1e-6


def test_convex_shapes_square_and_disk_limit():
    p = ConvexShapes(40)
    x = np.zeros(40)
    x[0] = 1.0                                # square [-1, 1]^2
    A, P, W = (v[0] for v in p.APW(x[None])[:3])
    assert (A, P, W) == pytest.approx((4.0, 8.0, 8.0 / 3.0))
    # every parameter in the box gives a convex polygon
    V = p.full_polygon(np.random.default_rng(2).random(40))
    e1 = np.roll(V, -1, 0) - V
    e2 = np.roll(e1, -1, 0)
    assert np.all(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] >= -1e-12)
    # isoperimetric-type bounds: A/P^2 <= 1/(4 pi), A^2/W <= 2 pi
    Y = p.F(p.sample(500, 3))
    assert np.all(Y[:, 0] <= 100 / (4 * np.pi) + 1e-9)
    assert np.all(Y[:, 1] <= 2 * np.pi + 1e-9)


def test_estimate_box_contains_images():
    p = SumProd()
    box = estimate_box(p, M=2000)
    Y = p.F(p.sample(2000, 5))
    assert np.all((Y[:, 0] > box[0]) & (Y[:, 0] < box[1]))
    assert np.all((Y[:, 1] > box[2]) & (Y[:, 1] < box[3]))


def test_objective_outside_box_is_rejected():
    p = TrDet(2)
    obj = bscvt.CVTObjective(p, 2, box=(-0.5, 0.5, -0.5, 0.5))
    f, g = obj(np.array([1.0, 1.0, 0.0, 0.1, 0.1, 0.0]))
    assert f == np.inf and np.all(g == 0)


def test_run_save_load(tmp_path):
    p = SumProd()
    res = bscvt.run(p, M0=12, nref=1, seed=0, lloyd_iters=5, alg2_iters=40, verbose=0)
    assert len(res.stages) == 2 and res.stages[1]["M"] > 12
    assert np.all((res.X >= 0) & (res.X <= 1))
    res.save(tmp_path / "r")
    r2 = Result.load(tmp_path / "r", p)
    assert np.array_equal(r2.X, res.X) and r2.box == res.box
    assert r2.energy == pytest.approx(res.energy)
    assert len(res.boundary_samples()) > 0
    # the final images are stored: no evaluation of F after loading
    r3 = Result.load(tmp_path / "r", None)
    assert np.allclose(r3.Y, res.Y)
    assert r3.boundary().loops


def test_run_rejects_too_small_box():
    with pytest.raises(ValueError):
        bscvt.run(SumProd(), M0=5, nref=0, box=(0.0, 0.1, 0.0, 0.1), verbose=0)


def test_run_normalized_reports_original_coordinates():
    p = SumProd()
    res = bscvt.run(p, M0=10, nref=0, seed=1, lloyd_iters=3, alg2_iters=20,
                    normalize=True, verbose=0)
    assert res.box == (0.0, 1.0, 0.0, 1.0)
    assert np.allclose(res.Y_original, p.F(res.X))
    assert np.all((res.Y >= 0) & (res.Y <= 1))


def test_finsler_hadwiger_matches_definition_and_theorem():
    """F agrees with X = Q/p^2, Y = 12 sqrt(3) S/p^2 (Heron) and the images
    lie in the exact diagram of Theorem 2 (arXiv:2508.06285)."""
    p = FinslerHadwiger()
    U = p.sample(2000, 7)
    a, b, c = p.sides(U).T
    per = a + b + c
    s = per / 2
    S = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0))
    Q = (a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2
    Y = p.F(U)
    assert np.allclose(Y[:, 0], Q / per ** 2, atol=1e-14)
    assert np.allclose(Y[:, 1], 12 * np.sqrt(3) * S / per ** 2, atol=1e-9)
    assert p.inside(Y).all()
    assert np.allclose(p.F(np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])),
                       [[0.0, 1.0], [0.125, 0.0], [0.5, 0.0]])   # equilateral, flat
    # boundary curves: isosceles triangles (u = v) give phi_+
    t = np.linspace(0.05, 1, 20)
    Yi = p.F(np.c_[t, t])
    assert np.allclose(Yi[:, 1], p.phi(Yi[:, 0], +1), atol=1e-10)


def test_finsler_hadwiger_run_stays_in_exact_diagram():
    p = FinslerHadwiger()
    res = bscvt.run(p, M0=15, nref=1, method="delaunay", seed=0, lloyd_iters=10,
                    alg2_iters=100, verbose=0)
    assert p.inside(res.Y).all()


def test_save_load_keeps_stage0_with_given_X0(tmp_path):
    # the initial samples used to be saved as "X0", overwriting stage 0
    p = SumProd()
    X0 = p.sample(12, rng=1)
    res = bscvt.run(p, X0=X0, nref=1, seed=0, lloyd_iters=5, alg2_iters=40, verbose=0)
    assert not np.array_equal(res.stages[0]["X"], X0)
    res.save(tmp_path / "r")
    r2 = Result.load(tmp_path / "r", p)
    for a, b in zip(r2.stages, res.stages):
        assert np.array_equal(a["X"], b["X"])
    assert np.array_equal(r2.X0, X0)


def test_standard_strategy_with_per_parameter_bounds():
    """lb, ub given as arrays of length n (documented in Problem): the
    standard strategy passed them unexpanded to the optimizer of M*n
    variables, which failed for M > 1."""
    def F(X):
        return np.c_[X[:, 0] + X[:, 1] * X[:, 2], X[:, 0] * X[:, 1] - X[:, 2] ** 2]

    lb, ub = np.array([-1.0, 0.0, 0.5]), np.array([1.0, 2.0, 1.0])
    p = bscvt.FunctionProblem(F, n=3, lb=lb, ub=ub, box=(-3, 4, -3, 3))
    res = bscvt.run(p, M0=12, nref=0, seed=0, strategy="standard", lloyd_iters=3,
                    alg2_iters=30, verbose=0)
    assert np.all(res.X >= lb - 1e-14) and np.all(res.X <= ub + 1e-14)
    assert np.isfinite(res.energy)

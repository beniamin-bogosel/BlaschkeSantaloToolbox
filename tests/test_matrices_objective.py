import numpy as np
import pytest

from bscvt import CVTObjective, TrDet


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_F_matches_numpy(d):
    p = TrDet(d)
    X = np.random.default_rng(d).uniform(-1, 1, (7, p.n))
    A = p.matrices(X)
    assert np.allclose(A, np.transpose(A, (0, 2, 1)))
    Y = p.F(X)
    assert np.allclose(Y[:, 0], np.trace(A, axis1=1, axis2=2))
    assert np.allclose(Y[:, 1], np.linalg.det(A))


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_jacobian_finite_differences(d):
    p = TrDet(d)
    X = np.random.default_rng(10 + d).uniform(-1, 1, (5, p.n))
    _, J = p.F_and_jac(X)
    e = 1e-6
    Jfd = np.stack([(p.F(X + e * E) - p.F(X - e * E)) / (2 * e)
                    for E in np.eye(p.n)], axis=-1)
    assert np.allclose(J, Jfd, atol=1e-8)


def test_matlab_ordering_d3():
    # BSMatFun.m: det = x1 x2 x3 + 2 x4 x5 x6 - x1 x6^2 - x2 x5^2 - x3 x4^2
    x = np.random.default_rng(0).uniform(-1, 1, 6)
    ref = (x[0] * x[1] * x[2] + 2 * x[3] * x[4] * x[5]
           - x[0] * x[5] ** 2 - x[1] * x[4] ** 2 - x[2] * x[3] ** 2)
    assert TrDet(3).F(x[None])[0, 1] == pytest.approx(ref)


@pytest.mark.parametrize("d", [2, 3, 4])
def test_objective_gradient(d):
    p = TrDet(d)
    M = 30
    obj = CVTObjective(p, M)
    rng = np.random.default_rng(20 + d)
    x = rng.uniform(-1, 1, M * p.n)
    f, g = obj(x)
    assert f == pytest.approx(obj.energy(x))
    D = rng.standard_normal(x.size)
    h = 1e-6
    fd = (obj(x + h * D)[0] - obj(x - h * D)[0]) / (2 * h)
    assert g @ D == pytest.approx(fd, rel=1e-5)

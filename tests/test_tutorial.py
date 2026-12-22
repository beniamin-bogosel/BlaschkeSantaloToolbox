"""User code of the tutorial (examples/tutorial/polygons.py): convex polygons
with prescribed normals, F = (4 pi A/P^2, A^2/(2 pi W))."""
import os
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "examples", "tutorial"),
                os.path.join(HERE, "..", "examples", "user_apw")]
import polygons                     # noqa: E402
from apw import polygon_APW         # noqa: E402  (independent implementation)


def hull_support(rng, N, k=10):
    Q = rng.uniform(-1, 1, (k, 2))
    _, r, _ = polygons.frame(N)
    return (Q[ConvexHull(Q).vertices] @ r.T).max(0)


@pytest.mark.parametrize("N", [8, 12])
def test_polygons_values_jacobian_constraints(N):
    rng = np.random.default_rng(N)
    X = np.array([hull_support(rng, N) for _ in range(4)])       # corners: zero edges
    A, b = polygons.convexity(N)
    assert (X @ A.T <= b + 1e-12).all()
    Y, J = polygons.F_and_jac(X)
    for x, y in zip(X, Y):
        V = polygons.vertices(x)
        keep = np.r_[True, np.linalg.norm(np.diff(V, axis=0), axis=1) > 1e-12]
        V = V[keep]
        if np.linalg.norm(V[0] - V[-1]) < 1e-12:
            V = V[:-1]
        a, p, w = polygon_APW(V)[:3]
        assert np.allclose(y, [4 * np.pi * a / p**2, a**2 / (2 * np.pi * w)], atol=1e-13)
    # one-sided differences towards an interior point (feasible direction)
    D = 0.3 * np.ones_like(X)
    e = 1e-7
    fd = (polygons.F_and_jac(X + e * D)[0] - Y) / e
    assert np.abs(np.einsum("mkn,mn->mk", J, D) - fd).max() < 1e-5
    # per-sample wrapper and degenerate polygon
    y1, J1 = polygons.f(X[0])
    assert np.allclose(y1, Y[0]) and np.allclose(J1, J[0])
    assert np.isnan(polygons.F_and_jac(np.zeros((1, N)))[0]).all()
    with pytest.raises(ValueError):
        polygons.f(np.zeros(N))
    # a segment (support values of [-1, 1] x {0}) is rejected as well
    _, r, _ = polygons.frame(N)
    seg = np.abs(r[:, 0])
    assert (seg @ A.T <= b + 1e-12).all() and np.isnan(polygons.F_and_jac(seg[None])[0]).all()
    # regular polygon: x = pi / (N tan(pi/N))
    assert np.isclose(polygons.F_and_jac(np.ones((1, N)))[0][0, 0], np.pi / (N * np.tan(np.pi / N)))


def test_example4_values_jacobian(monkeypatch):
    """Example 4 (bscvt.shapes.RoofFloor, F from bscvt.geometry): values
    agree with apw on random box points, the Jacobian with finite differences
    (interior and at the bounds), and a square gives the square's image."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)   # plotting is optional
    from ex4_graphs import RoofFloorAPW
    p = RoofFloorAPW(12)
    lb, ub = p.bounds()
    rng = np.random.default_rng(0)
    Z = lb + (ub - lb) * rng.random((20, p.n))
    Y, J = p.F_and_jac(Z)
    for z, y in zip(Z, Y):
        V = p.shape.vertices(z)
        keep = np.r_[True, np.linalg.norm(np.diff(V, axis=0), axis=1) > 1e-12]
        a, per, w = polygon_APW(V[keep])[:3]
        assert np.allclose(y, [4 * np.pi * a / per**2, a**2 / (2 * np.pi * w)], atol=1e-13)
    D, e = rng.normal(size=Z.shape), 1e-6
    Zi = np.clip(Z, lb + 1e-3, ub - 1e-3)
    cd = (p.F_and_jac(Zi + e * D)[0] - p.F_and_jac(Zi - e * D)[0]) / (2 * e)
    assert np.abs(np.einsum("mkn,mn->mk", p.F_and_jac(Zi)[1], D) - cd).max() < 1e-6 * np.abs(cd).max()
    Zb = Z.copy()
    Zb[:, :2] = 0.0                                                   # vertical sides of length 0
    Zb[:, 3:8] = 0.0                                                  # zero kinks
    fd = (p.F_and_jac(Zb + e * np.abs(D))[0] - p.F_and_jac(Zb)[0]) / e
    assert np.abs(np.einsum("mkn,mn->mk", p.F_and_jac(Zb)[1], np.abs(D)) - fd).max() < 1e-4 * np.abs(fd).max()
    sq = p.shape.from_polygon(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))
    assert np.allclose(p.F_and_jac(sq[None])[0][0], polygons.regular_polygons([4])[0], atol=1e-12)
    assert np.isnan(p.F_and_jac(np.zeros((1, p.n)))[0]).all()        # a segment: rejected

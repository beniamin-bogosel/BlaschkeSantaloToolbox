"""bscvt.shapes.RoofFloor and bscvt.geometry.first_moment."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from bscvt import geometry
from bscvt.shapes import RoofFloor


def _convex_ccw(V, tol=1e-12):
    E = np.roll(V, -1, 0) - V
    cross = E[:, 0] * np.roll(E[:, 1], -1) - E[:, 1] * np.roll(E[:, 0], -1)
    return cross.min() >= -tol * np.abs(cross).max()


@pytest.mark.parametrize("N", [2, 7, 24])
def test_every_box_point_is_a_convex_polygon(N):
    s = RoofFloor(N)
    lb, ub = s.bounds()
    assert len(lb) == s.n == 2 * N + 1
    rng = np.random.default_rng(N)
    Z = lb + (ub - lb) * rng.random((200, s.n))
    Z[:20] = np.where(rng.random((20, s.n)) < 0.5, lb, ub)       # box corners
    V = s.vertices(Z)
    assert V.shape == (200, 2 * N + 2, 2)
    assert all(_convex_ccw(v) for v in V)
    A, _ = geometry.area(V)
    assert (A >= -1e-15).all()


def test_vertices_linear_and_chain_rule():
    s = RoofFloor(10)
    lb, ub = s.bounds()
    rng = np.random.default_rng(0)
    Z = lb + (ub - lb) * rng.random((5, s.n))
    D = rng.normal(size=Z.shape)
    V0, V1 = s.vertices(Z), s.vertices(Z + D)
    assert np.allclose(V1[..., 0], V0[..., 0])                  # abscissae fixed
    assert np.allclose(V1[..., 1] - V0[..., 1], D @ s.By.T)
    # chain: d area along D equals chain(gA) . D (area is quadratic: exact with a small step)
    A, gA = geometry.area(V0)
    e = 1e-6
    fd = (geometry.area(s.vertices(Z + e * D))[0] - geometry.area(s.vertices(Z - e * D))[0]) / (2 * e)
    assert np.allclose(np.sum(s.chain(gA) * D, 1), fd, rtol=1e-8)


def test_perimeter_exact_and_smooth_at_zero_sides():
    s = RoofFloor(8)
    lb, ub = s.bounds()
    rng = np.random.default_rng(1)
    Z = lb + (ub - lb) * rng.random((6, s.n))
    Z[:, :2] = 0.0                                              # vertical sides of length 0
    P, dP = s.perimeter(Z)
    Pv = np.array([np.linalg.norm(np.roll(v, -1, 0) - v, axis=1).sum() for v in s.vertices(Z)])
    assert np.allclose(P, Pv)
    D = np.abs(rng.normal(size=Z.shape))                        # feasible direction
    e = 1e-7
    fd = (s.perimeter(Z + e * D)[0] - P) / e
    assert np.allclose(np.sum(dP * D, 1), fd, rtol=1e-5)


def test_from_polygon_and_sample():
    s = RoofFloor(12)
    lb, ub = s.bounds()
    sq = s.from_polygon(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))
    V = s.vertices(sq)
    A, _ = geometry.area(V[None])
    assert np.isclose(A[0], 0.5)                               # square with diameter 1
    assert np.isclose(np.linalg.norm(np.roll(V, -1, 0) - V, axis=1).sum(), 2 * np.sqrt(2))
    X = s.sample(10, 0)
    assert X.shape == (10, s.n) and (X >= lb).all() and (X <= ub).all()
    # a hull of random points: area and perimeter close to those of the polygon
    rng = np.random.default_rng(3)
    Q = rng.uniform(-1, 1, (12, 2))
    P = Q[ConvexHull(Q).vertices]
    z = s.from_polygon(P)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1).max()
    a0 = geometry.area(P[None])[0][0] / D**2
    assert abs(geometry.area(s.vertices(z)[None])[0][0] - a0) < 0.05 * a0


def test_first_moment_gradient_and_centroid():
    rng = np.random.default_rng(5)
    Q = rng.uniform(-1, 1, (15, 2))
    V = Q[ConvexHull(Q).vertices][None]
    S, gS = geometry.first_moment(V)
    A, _ = geometry.area(V)
    # centroid against a triangulation from vertex 0
    P = V[0]
    tri = [(P[0], P[i], P[i + 1]) for i in range(1, len(P) - 1)]
    a = np.array([0.5 * ((b - p0)[0] * (c - p0)[1] - (b - p0)[1] * (c - p0)[0]) for p0, b, c in tri])
    cen = np.array([(p0 + b + c) / 3 for p0, b, c in tri])
    assert np.allclose(S[0] / A[0], (a[:, None] * cen).sum(0) / a.sum())
    e = 1e-6
    for i in range(V.shape[1]):
        for d in range(2):
            Vp, Vm = V.copy(), V.copy()
            Vp[0, i, d] += e
            Vm[0, i, d] -= e
            fd = (geometry.first_moment(Vp)[0] - geometry.first_moment(Vm)[0])[0] / (2 * e)
            assert np.allclose(gS[0, :, i, d], fd, atol=1e-8)

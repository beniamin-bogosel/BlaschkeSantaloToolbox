"""The PDE example (examples/user_apt): torsion by the lightning method
(numpy only) and by FreeFEM (skipped without FreeFEM)."""
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "user_apt"))
from apt import (apt, apt_edges, edge_polygon, edges_from_polygon, polygon_AP, torsion,  # noqa: E402
                 torsion_rectangle, xy_polygon)
import fem_torsion  # noqa: E402
import lightning_torsion  # noqa: E402

needs_freefem = pytest.mark.skipif(
    not (os.environ.get("FREEFEM") or shutil.which("FreeFem++-nw") or shutil.which("FreeFem++")),
    reason="FreeFEM not installed")

SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
TRIANGLE = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
EXACT = [(SQUARE, torsion_rectangle(1, 1)), (TRIANGLE, np.sqrt(3) / 320)]


def check_invariances(V, T, G, rtol):
    # dilation about any point: sum_i grad_i . (V_i - c) = 4 T (T is 4-homogeneous)
    assert np.isclose(np.sum(G * (V - V.mean(0))), 4 * T, rtol=rtol)
    assert np.allclose(G.sum(0), 0, atol=rtol * np.abs(G).max())   # translation invariance


def fd_gradient(f, V, d):
    G = np.empty_like(V)
    for i in range(len(V)):
        for j in range(2):
            Vp, Vm = V.copy(), V.copy()
            Vp[i, j] += d
            Vm[i, j] -= d
            G[i, j] = (f(Vp) - f(Vm)) / (2 * d)
    return G


@pytest.mark.parametrize("V, exact", EXACT)
def test_lightning_exact_values(V, exact):
    T, G, err = lightning_torsion.torsion(V, tol=1e-9)
    assert abs(T / exact - 1) < 1e-10 and err < 1e-10
    check_invariances(V, T, G, 1e-10)


@pytest.mark.parametrize("t", [0.1, 0.01])
def test_lightning_thin_rectangles(t):
    V = np.array([[0, 0], [1, 0], [1, t], [0, t]])
    T, G, err = lightning_torsion.torsion(V, tol=1e-9)
    assert abs(T / torsion_rectangle(1, t) - 1) < 1e-7 and err < 1e-6
    check_invariances(V, T, G, 1e-8)


@pytest.mark.parametrize("V", [
    np.array([[-1, -0.3], [0.2, -0.9], [0.9, -0.2], [0.7, 0.6], [-0.1, 0.9], [-0.8, 0.4]]),
    np.array([[-0.5, 0], [0.5, 0], [0, 0.05]]),                          # a thin triangle
])
@pytest.mark.parametrize("tol, rtol", [(1e-9, 1e-5), (None, 1e-4)])
def test_lightning_gradient(V, tol, rtol):
    tol = lightning_torsion.TOL if tol is None else tol
    T, G, err = lightning_torsion.torsion(V, tol=tol)
    assert err <= max(tol, 1e-8)
    d = 1e-5 * np.ptp(V, 0).min()
    Gfd = fd_gradient(lambda W: lightning_torsion.torsion(W, tol=tol)[0], V, d)
    assert np.abs(G - Gfd).max() < rtol * np.abs(G).max()


def test_lightning_tiny_edge():
    # a square with a corner cut off by an edge of length ~1e-6
    V = np.array([[0, 0], [1, 0], [1, 1], [1e-6, 1 + 5e-7], [0, 1]])
    V[2:4] -= [0, 5e-7]
    T, G, err = lightning_torsion.torsion(V, tol=1e-9)
    assert err < 1e-8 and abs(T / torsion_rectangle(1, 1) - 1) < 1e-5
    check_invariances(V, T, G, 1e-8)


@needs_freefem
@pytest.mark.parametrize("V, exact", EXACT)
def test_freefem_exact_values(V, exact):
    T, G, nt = torsion(V)
    assert abs(T / exact - 1) < 1e-5
    check_invariances(V, T, G, 1e-10)


@needs_freefem
def test_solvers_agree():
    V = np.array([[-1, -0.3], [0.2, -0.9], [0.9, -0.2], [0.7, 0.6], [-0.1, 0.9], [-0.8, 0.4]])
    T1, G1, _ = lightning_torsion.torsion(V, tol=1e-9)
    T2, G2, _ = torsion(V)
    assert abs(T2 / T1 - 1) < 1e-4
    assert np.abs(G1 - G2).max() < 1e-3 * np.abs(G1).max()


@pytest.mark.parametrize("solver, tol, rtol", [("lightning", 1e-9, 1e-6), ("lightning", None, 1e-4),
                                              pytest.param("freefem", None, 1e-6, marks=needs_freefem)])
def test_apt_jacobian_and_bounds(solver, tol, rtol):
    p = np.random.default_rng(3).uniform(-1, 1, 12)
    y, J = apt(p, solver=solver, tol=tol)
    assert 0 < y[0] <= 1 and 0 < y[1] <= 1
    assert 1 / 3 <= y[1] / (2 * y[0]) <= 2 / 3                 # Polya / Makai
    d = 1e-6
    Jfd = np.empty_like(J)
    for k in range(len(p)):
        e = np.zeros_like(p)
        e[k] = d
        Jfd[:, k] = (apt(p + e, solver=solver, tol=tol)[0] - apt(p - e, solver=solver, tol=tol)[0]) / (2 * d)
    assert np.abs(J - Jfd).max() < rtol * np.abs(J).max()


def test_edge_polygon_convex_and_closed():
    p = np.random.default_rng(4).uniform(-1, 1, 14)
    V, C = edge_polygon(p)
    E = np.roll(V, -1, 0) - V
    assert len(V) == 8 and np.allclose(E.sum(0), 0)
    cross = E[:, 0] * np.roll(E[:, 1], -1) - E[:, 1] * np.roll(E[:, 0], -1)
    assert np.all(cross > 0)                                   # strictly convex, ccw
    d = 1e-7                                                   # C = dV/dv (linear map)
    for i in range(7):
        q = p.copy()
        q[2 * i] += d
        Vq, _ = edge_polygon(q)
        assert np.allclose((Vq - V)[:, 0] / d, C[:, i], atol=1e-6)


@pytest.mark.parametrize("tol, rtol", [(1e-9, 1e-6), (None, 1e-4)])
def test_apt_edges_jacobian_and_roundtrip(tol, rtol):
    p = np.random.default_rng(5).uniform(-1, 1, 10)
    y, J = apt_edges(p, tol=tol)
    d = 1e-6
    Jfd = np.array([(apt_edges(p + d * e, tol=tol)[0] - apt_edges(p - d * e, tol=tol)[0]) / (2 * d)
                    for e in np.eye(len(p))]).T
    assert np.abs(J - Jfd).max() < rtol * np.abs(J).max()
    V = np.array([[-1, -0.3], [0.2, -0.9], [0.9, -0.2], [0.7, 0.6], [-0.1, 0.9], [-0.8, 0.4]])
    q = edges_from_polygon(V, 5)                               # exactly 6 edges: no split
    y1, _ = apt_edges(q)
    y2, _ = xy_polygon(V / np.ptp(V, 0).max())
    assert np.allclose(y1, y2, rtol=1e-9)


@pytest.mark.parametrize("seed", [0, 1])
def test_lightning_default_tolerance_vs_reference(seed):
    # default (loose) tolerance against tol=1e-9: the bound is pessimistic,
    # the true errors are far below it
    from apt import edge_polygon
    for V in [edge_polygon(np.random.default_rng(seed).uniform(-1, 1, 2 * n))[0] for n in (5, 11, 23)] + [
            np.array([[0, 0], [1, 0], [1, 0.01], [0, 0.01]]), np.array([[-0.5, 0], [0.5, 0], [0, 0.03]])]:
        T, G, err = lightning_torsion.torsion(V)
        Tr, Gr, _ = lightning_torsion.torsion(V, tol=1e-9)
        assert err <= lightning_torsion.TOL
        assert abs(T / Tr - 1) < 1e-6
        assert np.abs(G - Gr).max() < 1e-5 * np.abs(Gr).max()


@pytest.mark.parametrize("V, exact", EXACT + [(np.array([[0, 0], [1, 0], [1, 0.1], [0, 0.1]]),
                                               torsion_rectangle(1, 0.1))])
def test_fem_exact_values(V, exact):
    T, G, err = fem_torsion.torsion(V)
    assert abs(T / exact - 1) < 1e-5 and err < 1e-4
    check_invariances(V, T, G, 1e-10)                          # exact for the moved-mesh derivative


@pytest.mark.parametrize("n", [11, 23])
def test_fem_vs_lightning(n):
    from apt import edge_polygon
    V = edge_polygon(np.random.default_rng(n).uniform(-1, 1, 2 * n))[0]
    T, G, _ = fem_torsion.torsion(V)
    Tl, Gl, _ = lightning_torsion.torsion(V, tol=1e-9)
    assert abs(T / Tl - 1) < 1e-4
    assert np.abs(G - Gl).max() < 1e-3 * np.abs(Gl).max()


def test_fem_merged_vertices():
    # a repeated vertex is merged; the two copies share its gradient
    V = np.array([[0, 0], [1, 0], [1, 1], [1, 1], [0, 1.0]])
    T, G, _ = fem_torsion.torsion(V)
    T0, G0, _ = fem_torsion.torsion(np.delete(V, 3, axis=0))
    assert T == T0 and np.allclose(G[2] + G[3], G0[2]) and np.allclose(G[2], G[3])


def test_apt_fem_jacobian():
    p = np.random.default_rng(3).uniform(-1, 1, 12)
    y, J = apt(p, solver="fem")
    yl, _ = apt(p, solver="lightning", tol=1e-9)
    assert np.allclose(y, yl, rtol=1e-4)
    d = 1e-6
    Jfd = np.array([(apt(p + d * e, solver="fem")[0] - apt(p - d * e, solver="fem")[0]) / (2 * d)
                    for e in np.eye(len(p))]).T
    assert np.abs(J - Jfd).max() < 1e-3 * np.abs(J).max()


# --- convex parametrizations (examples/user_apt/convex_param.py) -----------

def _fd_vertices(fmap, x, d=1e-7):
    return np.stack([(fmap(x + d * e)[0] - fmap(x - d * e)[0]) / (2 * d) for e in np.eye(len(x))], -1)


def test_convex_param_jacobians_and_convexity():
    import convex_param as cp
    rng = np.random.default_rng(6)
    P = rng.uniform(-1, 1, (12, 2))
    from scipy.spatial import ConvexHull
    P = P[ConvexHull(P).vertices]
    N = 24
    C = cp.convexity_matrix(N)
    p = cp.support_of_polygon(P, N) + 0.01            # strictly feasible
    g = 1 / cp.radial_of_polygon(P, N)
    assert (C @ p).min() >= -1e-12 and (C @ g).min() >= -1e-12   # Prop. 2.5 / inscribed
    w = cp.snn_of_polygon(P, 12, beta=0.2, rng=0)
    for fmap, x in [(cp.support, p), (cp.gauge, g), (cp.snn, w)]:
        V, dV = fmap(x)
        assert np.allclose(dV, _fd_vertices(fmap, x), atol=1e-6 * np.abs(dV).max())
        E = np.roll(V, -1, 0) - V
        cross = E[:, 0] * np.roll(E[:, 1], -1) - E[:, 1] * np.roll(E[:, 0], -1)
        assert cross.min() >= -1e-9 * np.abs(cross).max()       # convex, ccw
    # gauge samples of the polygon reproduce its vertices on the rays (inscribed)
    Vg, _ = cp.gauge(g)
    assert abs(polygon_AP(Vg)[0] / polygon_AP(P - P.mean(0))[0] - 1) < 0.05


def test_convex_param_xy_jacobian():
    import convex_param as cp
    N = 24
    p = 1 + 0.2 * np.cos(2 * np.arange(N) * 2 * np.pi / N)       # smooth convex shape
    assert (cp.convexity_matrix(N) @ p).min() > 0
    for fmap, x in [(cp.support, p), (cp.gauge, p)]:
        y, J = cp.xy_param(*fmap(x), solver="lightning")
        f = lambda z: cp.xy_param(*fmap(z), solver="lightning")[0]   # noqa: E731
        Jfd = np.stack([(f(x + 1e-6 * e) - f(x - 1e-6 * e)) / 2e-6 for e in np.eye(N)], -1)
        assert np.abs(J - Jfd).max() < 1e-4 * np.abs(J).max()


@pytest.mark.parametrize("s, eps", [(0.5, -1e-15), (0.5, 0.0), (0.37, -1e-15), (0.37, 1e-15)])
def test_fem_flat_vertex(s, eps):
    """A vertex on a straight edge (collinear neighbours, possibly reflex by
    round-off, as produced by the support parametrization) is the same
    polygon as without it. Before the fix: 'mean value coordinates: node on
    the boundary' (a mesh edge along the boundary, skipping the vertex)."""
    import fem_torsion as ft
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    V = np.array([[0, 0], [s, eps], [1, 0], [1, 1], [0, 1.0]])
    T0, G0, _ = ft.torsion(sq)
    T, G, _ = ft.torsion(V)
    assert abs(T / T0 - 1) < 2e-5
    # moving a square corner moves the flat vertex by the interpolation weight
    Gsq = np.array([G[0] + (1 - s) * G[1], G[2] + s * G[1], G[3], G[4]])
    assert np.allclose(Gsq, G0, atol=5e-4 * np.abs(G0).max())
    assert np.all(np.isfinite(G)) and G[1, 1] < 0          # pushing the flat vertex inward


def test_fem_support_polygons_that_failed():
    """Support-parametrization polygons (N = 48) on which the FEM failed in a
    pilot run: collinear vertices (reflex by round-off) and vertex pairs
    ~1e-8 apart. Now finite, and equal to the FEM value of the same polygon
    without its flat vertices."""
    import os
    import convex_param as cp
    import fem_torsion as ft
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "support48_fem_failures.npz"))
    for x in d["X"]:
        y, J = cp.apt_support(x)
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(J))
        V, dV = cp.support(x)
        Vm, _ = cp.merge_vertices(V, dV, 1e-6 * np.ptp(V, 0).max())
        while True:                                        # drop flat vertices
            E = np.roll(Vm, -1, 0) - Vm
            Ep = np.roll(E, 1, 0)
            sn = (Ep[:, 0] * E[:, 1] - Ep[:, 1] * E[:, 0]) / np.linalg.norm(E, axis=1) \
                / np.linalg.norm(Ep, axis=1)
            flat = np.flatnonzero(np.abs(sn) < 1e-9)
            if not len(flat):
                break
            Vm = np.delete(Vm, flat[0], 0)
        Tr = ft.torsion(Vm)[0]
        A = 0.5 * np.sum(Vm[:, 0] * np.roll(Vm[:, 1], -1) - np.roll(Vm[:, 0], -1) * Vm[:, 1])
        assert abs(y[1] - 8 * np.pi * Tr / A ** 2) < 3e-5


def test_convex_param_edge_lengths():
    """Edge-length parametrization: the polygon with normals r_i and support
    values p_i (closed, convex, perimeter 1); Jacobian equal to the vertex
    chain rule away from corners and to one-sided differences at corners
    (where the equal split among merged vertices of xy_param is wrong)."""
    import convex_param as cp
    from scipy.spatial import ConvexHull
    N = 48
    h = 2 * np.pi / N
    rng = np.random.default_rng(1)

    def hull_z():
        Q = rng.uniform(-1, 1, (12, 2))
        return cp.edges_of_polygon(Q[ConvexHull(Q).vertices], N)

    l0, L, _, elim = cp.edge_lengths(N)
    _, r, t = cp.angles(N)
    Q = rng.uniform(-1, 1, (12, 2))
    P = Q[ConvexHull(Q).vertices]
    z = cp.edges_of_polygon(P, N)
    l = l0 + L @ z
    assert l.min() >= -1e-14 and np.isclose(l.sum(), 1.0)
    assert np.allclose(l @ t, 0, atol=1e-14)                            # closed
    p = cp.support_of_polygon(P, N)
    H = p[:, None] * r + ((p * np.cos(h) - np.roll(p, 1)) / np.sin(h))[:, None] * t
    per = np.linalg.norm(np.roll(H, -1, 0) - H, axis=1).sum()
    V, dV = cp.edges(z)
    assert np.allclose((H - H[0]) / per, V, atol=1e-13)
    assert np.allclose(dV, _fd_vertices(cp.edges, z), atol=1e-7)
    # away from corners: same Jacobian as the vertex chain rule
    zi = 0.5 * z + 0.5 * np.full(N - 3, 1 / N)
    assert np.abs(cp.apt_edges(zi)[1] - cp.xy_param(*cp.edges(zi), tol=1e-6)[1]).max() < 1e-12
    # at corners (30+ zero edges): one-sided second-order differences toward another sample
    for _ in range(2):
        z = hull_z()
        dz = hull_z() - z
        assert ((l0 + L @ z) < 1e-12).sum() >= 30
        F, J = cp.apt_edges(z)
        e = 1e-4
        fd = (4 * cp.apt_edges(z + e * dz)[0] - 3 * F - cp.apt_edges(z + 2 * e * dz)[0]) / (2 * e)
        assert abs(J[0] @ dz - fd[0]) < 1e-4 * abs(fd[0])               # x: exact in l
        assert abs(J[1] @ dz - fd[1]) < 0.02 * np.abs(fd).max()           # y: FEM gradient

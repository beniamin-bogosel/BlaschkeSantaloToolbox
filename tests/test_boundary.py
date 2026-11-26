import numpy as np
import pytest

from bscvt.boundary import distance_to_curve, extract_boundary


def hex_points(region, h=0.05):
    """Hexagonal lattice (like CVT samples) restricted to a region."""
    xs = np.arange(-1.5, 1.5, h)
    ys = np.arange(-1.5, 1.5, h * np.sqrt(3) / 2)
    P = np.array([(x + (i % 2) * h / 2, y) for i, y in enumerate(ys) for x in xs])
    return P[region(P)]


def test_disk_boundary():
    P = hex_points(lambda P: np.hypot(P[:, 0], P[:, 1]) <= 1)
    b = extract_boundary(P)
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    d = distance_to_curve(b.loops[0], np.c_[np.cos(t), np.sin(t)])
    assert len(b.loops) == 1
    assert d["hausdorff"] < 0.05
    assert b.area == pytest.approx(np.pi, rel=0.06)


def test_concave_region_is_not_convexified():
    # crescent: unit disk minus a disk centred at (0.8, 0)
    region = lambda P: (np.hypot(P[:, 0], P[:, 1]) <= 1) & (np.hypot(P[:, 0] - 0.8, P[:, 1]) >= 0.6)
    P = hex_points(region)
    b = extract_boundary(P)
    assert len(b.loops) == 1
    exact_area = 0.0
    g = np.linspace(-1, 1, 801)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    exact_area = region(G).mean() * 4
    assert b.area == pytest.approx(exact_area, rel=0.12)
    from scipy.spatial import ConvexHull
    assert b.area < 0.9 * ConvexHull(P).volume


def test_distance_to_curve_identical():
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    C = np.c_[np.cos(t), np.sin(t)]
    assert distance_to_curve(C, C)["hausdorff"] == pytest.approx(0.0, abs=1e-12)


def test_result_boundary_finsler_hadwiger():
    import bscvt
    from bscvt.problems import FinslerHadwiger
    p = FinslerHadwiger()
    res = bscvt.run(p, M0=20, nref=2, method="delaunay", seed=0, verbose=0)
    b = res.boundary()
    d = distance_to_curve(b.loops[0], p.exact_boundary(4000))
    assert len(b.loops) == 1 and d["hausdorff"] < 1.5 * b.spacing

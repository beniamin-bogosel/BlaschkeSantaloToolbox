import numpy as np
import pytest

from bscvt import clipped_voronoi

BOX = (-2.0, 3.0, -1.0, 1.5)
AREA = (BOX[1] - BOX[0]) * (BOX[3] - BOX[2])


def box_energy(y, box):
    a, b, c, d = box
    return ((d - c) * ((b - y[0]) ** 3 - (a - y[0]) ** 3) / 3
            + (b - a) * ((d - y[1]) ** 3 - (c - y[1]) ** 3) / 3)


def random_points(M, seed=0, box=BOX):
    rng = np.random.default_rng(seed)
    a, b, c, d = box
    return np.c_[rng.uniform(a, b, M), rng.uniform(c, d, M)]


def test_single_point_fills_box():
    y = np.array([[0.3, -0.2]])
    v = clipped_voronoi(y, BOX)
    assert v["area"][0] == pytest.approx(AREA)
    assert v["centroid"][0] == pytest.approx([0.5, 0.25])
    assert v["G"] == pytest.approx(box_energy(y[0], BOX))


@pytest.mark.parametrize("M", [2, 10, 500])
def test_partition_of_box(M):
    Y = random_points(M, seed=M)
    v = clipped_voronoi(Y, BOX)
    assert np.all(v["area"] > 0)
    assert v["area"].sum() == pytest.approx(AREA)
    # sum of first moments equals the first moment of the box
    m1 = (v["area"][:, None] * v["centroid"]).sum(0)
    assert m1 == pytest.approx(AREA * np.array([0.5, 0.25]))


def test_energy_gradient_matches_finite_differences():
    Y = random_points(40, seed=3)
    v = clipped_voronoi(Y, BOX)
    D = np.random.default_rng(4).standard_normal(Y.shape)
    h = 1e-6
    fd = (clipped_voronoi(Y + h * D, BOX)["G"]
          - clipped_voronoi(Y - h * D, BOX)["G"]) / (2 * h)
    assert np.sum(v["grad"] * D) == pytest.approx(fd, rel=1e-6)


def test_duplicate_points():
    Y = random_points(20, seed=5)
    Yd = np.vstack([Y, Y[:3]])
    v = clipped_voronoi(Yd, BOX)
    assert v["nduplicates"] == 3
    assert v["area"].sum() == pytest.approx(AREA)
    assert v["G"] == pytest.approx(clipped_voronoi(Y, BOX)["G"])
    assert np.all(np.isfinite(v["centroid"]))


@pytest.mark.parametrize("sites", [[[0.5, 0.0]], [[0.0, 0.0], [0.5, 0.5]]])
def test_qhull_nearly_coincident_sites(sites):
    # Qhull can omit the last site or an interior one in sorted order.
    # Either way its empty cell must not change the preceding polygon.
    box = (-1.0, 1.0, -1.0, 1.0)
    ref = clipped_voronoi(sites, box, backend="qhull")
    x, y = sites[-1]
    v = clipped_voronoi(sites + [[np.nextafter(x, 1.0), y]], box, backend="qhull")
    assert v["area"].sum() == pytest.approx(4.0, abs=1e-12)
    assert v["G"] == pytest.approx(ref["G"], abs=1e-12)
    assert v["grad"][-2:].sum(0) == pytest.approx(ref["grad"][-1], abs=1e-12)
    assert np.all(np.isfinite(v["centroid"]))


def test_cells_are_returned():
    Y = random_points(15, seed=6)
    v = clipped_voronoi(Y, BOX, return_cells=True)
    for poly, a in zip(v["cells"], v["area"]):
        x, y = poly[:, 0], poly[:, 1]
        assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) == pytest.approx(a)


@pytest.mark.parametrize("case", ["uniform", "clustered", "grid", "collinear", "three"])
def test_fast_matches_reference(case):
    from bscvt.voronoi import clipped_voronoi_reference
    rng = np.random.default_rng(7)
    box = BOX
    if case == "uniform":
        Y = random_points(800, seed=8)
    elif case == "clustered":            # small cloud in a large box
        Y = 0.05 * rng.standard_normal((300, 2)) + [0.3, 0.2]
    elif case == "grid":                 # cocircular quadruples
        g = np.linspace(-0.9, 0.9, 12)
        Y = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    elif case == "collinear":
        Y = np.c_[np.linspace(-1.5, 2.5, 30), np.zeros(30)]
    else:
        Y = random_points(3, seed=9)
    a = clipped_voronoi(Y, box)
    b = clipped_voronoi_reference(Y, box)
    assert a["G"] == pytest.approx(b["G"], rel=1e-12)
    assert np.allclose(a["area"], b["area"], atol=1e-12)
    assert np.allclose(a["grad"], b["grad"], atol=1e-12)

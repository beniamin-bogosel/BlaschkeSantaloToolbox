"""Native (Geogram) backend: skipped if the library has not been built."""
import numpy as np
import pytest

from bscvt import TrDet, _native
from bscvt.voronoi import clipped_voronoi, clipped_voronoi_reference

pytestmark = pytest.mark.skipif(not _native.available(),
                                reason=f"native backend: {_native.status()}")

BOX = (-2.0, 3.0, -1.0, 1.5)


def cases():
    rng = np.random.default_rng(0)
    g = np.linspace(-0.9, 0.9, 12)
    yield "uniform", rng.uniform([-2, -1], [3, 1.5], (1000, 2))
    yield "clustered", 0.05 * rng.standard_normal((300, 2)) + [0.3, 0.2]
    yield "grid", np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    yield "collinear", np.c_[np.linspace(-1.5, 2.5, 30), np.zeros(30)]
    yield "three", rng.uniform([-2, -1], [3, 1.5], (3, 2))
    yield "one", np.array([[0.1, 0.2]])
    yield "duplicates", np.vstack([rng.uniform(-1, 1, (40, 2))] * 2)
    # images of samples with entries at the bounds (exactly collinear hull)
    p = TrDet(2)
    X = rng.choice([-1.0, 1.0, 0.0, 0.5], size=(200, 3))
    yield "tr-det", p.F(X) * 0.5 + [0.0, 0.1]      # strictly inside BOX


@pytest.mark.parametrize("name,Y", list(cases()), ids=[c[0] for c in cases()])
def test_native_matches_reference(name, Y):
    a = clipped_voronoi(Y, BOX, backend="native")
    b = clipped_voronoi_reference(Y, BOX)
    assert a["G"] == pytest.approx(b["G"], rel=1e-12)
    assert np.allclose(a["area"], b["area"], atol=1e-12)
    assert np.allclose(a["grad"], b["grad"], atol=1e-11)


def test_cache_along_moving_points():
    rng = np.random.default_rng(1)
    Y = rng.uniform([-2, -1], [3, 1.5], (500, 2))
    cache = {"refresh": 1000}
    for k in range(30):
        Y = np.clip(Y + 0.02 * rng.standard_normal(Y.shape), [-1.99, -0.99], [2.99, 1.49])
        a = clipped_voronoi(Y, BOX, cache=cache)
        b = clipped_voronoi(Y, BOX, backend="qhull")
        assert a["G"] == pytest.approx(b["G"], rel=1e-12)
        assert np.allclose(a["grad"], b["grad"], atol=1e-11)
    assert cache["calls"] == 30


def test_cache_with_stale_flags_of_wrong_size():
    Y = np.random.default_rng(2).uniform(-1, 1, (50, 2))
    cache = {"flags": np.zeros(7, np.uint8), "calls": 3}
    a = clipped_voronoi(Y, BOX, cache=cache)
    assert a["G"] == pytest.approx(clipped_voronoi_reference(Y, BOX)["G"], rel=1e-12)
    assert len(cache["flags"]) == 50


def test_points_on_the_box_boundary_are_rejected():
    with pytest.raises(ValueError):
        clipped_voronoi(np.array([[0.0, -1.0], [0.5, 0.5]]), BOX)



def test_bitwise_reproducible_across_processes():
    # The cells must not depend on how Geogram stores the triangulation
    # (vertex order in a triangle, triangle numbering), which can change from
    # one process to the next; otherwise round-off differences are amplified
    # by the optimization and runs with the same seed give different
    # diagrams. A short run, repeated in fresh processes, must give the same
    # bits (with the storage-dependent version: different results each time).
    import subprocess
    import sys
    code = ("import hashlib, numpy as np, bscvt; "
            "r = bscvt.run(bscvt.TrDet(2), M0=30, nref=1, seed=0, verbose=0, "
            "method='delaunay', lloyd_iters=20, alg2_iters=100); "
            "print(hashlib.sha1(np.ascontiguousarray(r.X).tobytes()).hexdigest())")
    out = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() for _ in range(3)}
    assert len(out) == 1

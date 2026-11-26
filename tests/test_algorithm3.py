import numpy as np
import pytest

from bscvt import CVTObjective, TrDet
from bscvt.lloyd import lloyd
from bscvt.multigrid import multigrid
from bscvt.projection import project, recenter
from bscvt.refine import refine_delaunay, refine_spheres


@pytest.mark.parametrize("d", [2, 3, 4])
def test_project_reaches_attainable_targets(d):
    p = TrDet(d)
    rng = np.random.default_rng(d)
    Xt = rng.uniform(-1, 1, (100, p.n))
    C = p.F(Xt)
    X0 = np.clip(Xt + 0.05 * rng.standard_normal(Xt.shape), -1, 1)
    X, info = project(p, X0, C, return_info=True)
    assert np.all(np.abs(X) <= 1)
    assert np.median(info["residual"]) < 1e-4


@pytest.mark.parametrize("d", [2, 3])
def test_recenter_preserves_image(d):
    p = TrDet(d)
    X = np.random.default_rng(1).uniform(-1, 1, (20, p.n))
    X[:, 0] = 1.0                                  # put samples on the boundary
    Xr, moved = recenter(p, X)
    assert moved.sum() >= 10
    assert np.allclose(p.F(Xr), p.F(X), atol=1e-9)
    assert np.all(np.abs(Xr[moved]).max(1) < np.abs(X[moved]).max(1))


def test_refine_spheres_geometry():
    p = TrDet(3)
    X = np.random.default_rng(2).uniform(-0.8, 0.8, (30, p.n))
    Xn, info = refine_spheres(p, X, nadd=6, factor=0.01)
    assert info["n_added"] == len(Xn) - len(X) > 0
    assert np.all(np.abs(Xn) <= 1)
    # first-order: images lie on a circle of radius r around F(x0)
    from bscvt.refine import nearest_neighbor_distance
    Y = p.F(X)
    r = 0.01 * nearest_neighbor_distance(Y)
    Yn = p.F(Xn[len(X):len(X) + 6])
    assert np.allclose(np.linalg.norm(Yn - Y[0], axis=1), r[0], rtol=1e-2)


def test_refine_delaunay_adds_midpoints():
    p = TrDet(2)
    X = np.random.default_rng(3).uniform(-1, 1, (40, p.n))
    Xn, info = refine_delaunay(p, X)
    assert info["n_added"] == info["n_selected"] == len(Xn) - len(X) > 0


def test_lloyd_decreases_energy():
    p = TrDet(2)
    X0 = np.random.default_rng(4).uniform(-1, 1, (50, p.n))
    r = lloyd(p, X0, maxiter=20)
    E = r["history"][:, 1]
    assert E[-1] < E[0]


def test_multigrid_small():
    p = TrDet(2)
    X0 = np.random.default_rng(5).uniform(-1, 1, (15, p.n))
    st = multigrid(p, X0, nref=1, lloyd_iters=5, alg2_iters=50, verbose=0)
    assert len(st) == 2 and st[1]["M"] > st[0]["M"]
    assert np.all(np.abs(st[1]["X"]) <= 1)


def test_recenter_maxnorm_beats_p10():
    # several entries near the bounds: the p = 10 minimizer keeps max|x| ~ 1
    p = TrDet(3)
    X = np.array([[0.917, -0.339, 0.917, -1.0, -1.0, -1.0],
                  [-0.051, -0.781, -0.781, -0.996, -0.996, 0.998]])
    Xinf, minf = recenter(p, X)
    X10, _ = recenter(p, X, p=10)
    assert minf.all()
    assert np.allclose(p.F(Xinf), p.F(X), atol=1e-9)
    assert np.all(np.abs(Xinf).max(1) < np.abs(X10).max(1) - 1e-2)


def test_refine_spheres_projects_candidates_leaving_X():
    from bscvt.problems import ConvexShapes
    p = ConvexShapes(12)
    rng = np.random.default_rng(6)
    X = rng.random((20, 12))
    X[:, 3:7] = 0.0                       # flat sides: candidates leave X
    Xd, infod = refine_spheres(p, X, outside="discard")
    Xp, infop = refine_spheres(p, X, outside="project")
    assert infop["n_added"] > infod["n_added"]
    assert np.all((Xp >= 0) & (Xp <= 1))
    assert infop["n_full_rank"] == 20     # relative rank test

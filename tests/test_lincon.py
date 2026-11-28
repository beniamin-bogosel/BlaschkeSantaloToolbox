"""Problems with linear constraints (problem.lincon): every algorithm keeps
the samples feasible and still does its job."""
import numpy as np
import pytest

from bscvt.feasible import Feasible
from bscvt.problem import FunctionProblem


def toy():
    """x in [0,1]^3 with x0 + x1 <= 1; F ~ (x0, x1): the diagram is close to
    the triangle (0,0), (1,0), (0,1)."""
    def F(X):
        return np.c_[X[:, 0] + 0.1 * X[:, 2] ** 2, X[:, 1] + 0.1 * np.sin(X[:, 2])]

    def jac(X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = 1
        J[:, 1, 1] = 1
        J[:, 0, 2] = 0.2 * X[:, 2]
        J[:, 1, 2] = 0.1 * np.cos(X[:, 2])
        return J
    return FunctionProblem(F, n=3, lb=0.0, ub=1.0, jac=jac, box=(-0.2, 1.4, -0.2, 1.4),
                           lincon=(np.array([[1.0, 1.0, 0.0]]), np.array([1.0])), name="toy")


def test_sample_and_project():
    from bscvt.projection import project
    p = toy()
    X = p.sample(50, rng=0)
    F = Feasible(p)
    assert F.contains(X).all()
    rng = np.random.default_rng(1)
    C = rng.uniform(0.05, 0.45, (20, 2))                      # reachable targets
    Z, info = project(p, X[:20], C, return_info=True)
    assert F.contains(Z).all() and info["residual"].max() < 1e-6
    C2 = rng.uniform(0.8, 1.2, (10, 2))                       # beyond the edge x0 + x1 = 1
    Z2 = project(p, X[:10], C2)
    assert F.contains(Z2).all()


def test_economical_steps_stay_feasible():
    from bscvt.economical import gauss_newton_step, lloyd_linearized, recenter_batched
    p = toy()
    F = Feasible(p)
    X = p.sample(30, rng=2)
    Y, J = p.F_and_jac(X)
    A, b = p.lincon
    lb, ub = p.bounds()
    d = gauss_newton_step(J, np.full((30, 2), 0.5), lb - X, ub - X, lin=(A, b - X @ A.T))
    assert F.contains(X + d).all()
    r = lloyd_linearized(p, X, maxiter=5)
    assert F.contains(r["X"]).all()
    Xr, moved = recenter_batched(p, r["X"])
    assert F.contains(Xr).all()
    assert np.allclose(p.F(Xr[moved]), p.F(r["X"][moved]), atol=1e-6)


def test_refine_and_recenter_stay_feasible():
    from bscvt.projection import recenter
    from bscvt.refine import refine_delaunay, refine_spheres
    p = toy()
    F = Feasible(p)
    X = p.sample(25, rng=3)
    Xs, _ = refine_spheres(p, X, nadd=5, factor=0.5)
    Xd, _ = refine_delaunay(p, X)
    assert F.contains(Xs).all() and F.contains(Xd).all() and len(Xs) > 25 and len(Xd) > 25
    Xr, moved = recenter(p, X)
    assert F.contains(Xr).all()


def test_run_rejects_infeasible_start():
    import bscvt
    p = toy()
    with pytest.raises(ValueError):
        bscvt.run(p, X0=np.full((5, 3), 0.9), nref=0, verbose=0)


# --- validation on problems with known answers --------------------------------

def pentagon_identity():
    """F(x) = x on the regular pentagon {A x <= b} inside the box [-1.5, 1.5]^2:
    the diagram is the pentagon itself."""
    th = 2 * np.pi * (np.arange(5) + 0.25) / 5
    A = np.c_[np.cos(th), np.sin(th)]
    b = np.full(5, np.cos(np.pi / 5))                 # circumradius 1
    p = FunctionProblem(lambda X: X.copy(), n=2, lb=-1.5, ub=1.5,
                        jac=lambda X: np.broadcast_to(np.eye(2), (len(X), 2, 2)).copy(),
                        box=(-1.2, 1.2, -1.2, 1.2), lincon=(A, b), name="pentagon")
    ang = 2 * np.pi * np.arange(5) / 5 + np.pi / 2
    verts = np.c_[np.cos(ang), np.sin(ang)]
    return p, verts


@pytest.mark.parametrize("strategy, method", [("standard", "spheres"), ("standard", "delaunay"),
                                              ("economical", "delaunay")])
def test_identity_on_pentagon(strategy, method):
    import bscvt
    from bscvt.boundary import densify, distance_to_curve
    p, verts = pentagon_identity()
    res = bscvt.run(p, M0=15, nref=1, method=method, strategy=strategy, seed=0, verbose=0,
                    lloyd_iters=20, alg2_iters=200, tr_iters=30)
    F = Feasible(p)
    for st in res.stages:
        assert F.contains(st["X"], tol=1e-9).all()
    Y = res.Y
    h = np.sqrt(np.sqrt(27) / 4 * 1.1756 ** 2 / len(Y))  # ~ sample spacing (pentagon area 2.38)
    # the boundary samples lie on the pentagon and the hull of the images fills it
    from scipy.spatial import ConvexHull
    hull = Y[ConvexHull(Y).vertices]
    d_max = distance_to_curve(densify(np.vstack([hull, hull[:1]]), h / 10),
                              densify(np.vstack([verts, verts[:1]]), h / 10))["hausdorff"]
    assert d_max < 1.5 * h


def test_box_as_inequalities_matches_box():
    """TrDet(2) with its box [-1,1]^3 written as linear inequalities inside
    the box [-2,2]^3: same feasible set, same initial samples -> comparable
    energies (different optimizers, nonconvex energy)."""
    import bscvt
    base = bscvt.TrDet(2)
    lin = FunctionProblem(base.F, n=3, lb=-2.0, ub=2.0,
                          jac=lambda X: base.F_and_jac(X)[1], box=base.box,
                          lincon=(np.vstack([np.eye(3), -np.eye(3)]), np.ones(6)), name="trdet2-lin")
    X0 = base.sample(20, rng=0)
    kw = dict(X0=X0, nref=1, method="delaunay", strategy="standard", verbose=0,
              lloyd_iters=20, alg2_iters=300, seed=0)
    r_box = bscvt.run(base, **kw)
    r_lin = bscvt.run(lin, **kw)
    assert Feasible(lin).contains(r_lin.X, tol=1e-9).all()
    e_box, e_lin = r_box.stages[-1]["energy"], r_lin.stages[-1]["energy"]
    assert abs(e_lin / e_box - 1) < 0.03


def test_small_support_problem_runs_feasibly():
    """Support-function parametrization (Bogosel 2022), N = 12, with a cheap
    geometric map (4 pi A/P^2, A^2/(2 pi W)); finite-difference Jacobian."""
    import bscvt
    N = 12
    th = 2 * np.pi * np.arange(N) / N
    r, t = np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]
    hstep = 2 * np.pi / N
    C = -2 * np.cos(hstep) * np.eye(N)
    i = np.arange(N)
    C[i, (i + 1) % N] += 1
    C[i, (i - 1) % N] += 1

    def F(Pm):                                         # vectorized over the samples
        Q = (np.roll(Pm, -1, 1) - np.roll(Pm, 1, 1)) / (2 * np.sin(hstep))
        V = Pm[:, :, None] * r + Q[:, :, None] * t         # (M, N, 2)
        Vn = np.roll(V, -1, 1)
        cr = V[..., 0] * Vn[..., 1] - Vn[..., 0] * V[..., 1]
        A = 0.5 * cr.sum(1)
        P = np.linalg.norm(Vn - V, axis=2).sum(1)
        c = np.einsum("mnk,mn->mk", V + Vn, cr) / (6 * A[:, None])
        W = np.sum(cr * ((V ** 2).sum(2) + (V * Vn).sum(2) + (Vn ** 2).sum(2)), 1) / 12 \
            - A * (c ** 2).sum(1)
        return np.c_[4 * np.pi * A / P ** 2, A ** 2 / (2 * np.pi * W)]
    p = FunctionProblem(F, n=N, lb=0.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1),
                        lincon=(-C, np.zeros(N)), name="support12")
    Fs = Feasible(p)
    for strategy in ("standard", "economical"):
        res = bscvt.run(p, M0=10, nref=1, method="delaunay", strategy=strategy, seed=1, verbose=0,
                        lloyd_iters=10, alg2_iters=100, tr_iters=15)
        for st in res.stages:
            assert Fs.contains(st["X"], tol=1e-9).all()
        Y = res.Y
        assert np.all(np.isfinite(Y)) and Y[:, 0].max() <= 1 + 1e-9    # isoperimetric

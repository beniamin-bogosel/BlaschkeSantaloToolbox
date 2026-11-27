"""Batch-economical algorithms: one batch of evaluations per iteration."""
import numpy as np
import pytest

import bscvt
from bscvt.economical import (cvt_trust_region, gauss_newton_step, lloyd_linearized,
                              recenter_batched)
from bscvt.objective import CVTObjective
from bscvt.problems import FinslerHadwiger, TrDet
from bscvt.user import Counted


def test_gauss_newton_step_solves_and_respects_bounds():
    rng = np.random.default_rng(0)
    J = rng.standard_normal((6, 2, 5))
    r = rng.standard_normal((6, 2))
    d = gauss_newton_step(J, r, -10 * np.ones((6, 5)), 10 * np.ones((6, 5)))
    assert np.allclose(np.einsum("mkn,mn->mk", J, d), r, atol=1e-8)
    lo, hi = -0.05 * np.ones((6, 5)), 0.05 * np.ones((6, 5))
    d = gauss_newton_step(J, r, lo, hi)
    assert np.all((d >= lo) & (d <= hi))
    d0 = gauss_newton_step(np.zeros((2, 2, 3)), np.ones((2, 2)),
                           -np.ones((2, 3)), np.ones((2, 3)))
    assert np.all(d0 == 0)                       # zero Jacobian: no step, no NaN


def test_lloyd_linearized_one_batch_per_step():
    p = Counted(TrDet(3))
    X0 = p.sample(60, 1)
    r = lloyd_linearized(p, X0, maxiter=10, tol=0)
    assert p.stats["batches"] == r["nit"] + 1
    E = r["history"][:, 1]
    assert E[-1] < E[0]
    assert np.all(np.abs(r["X"]) <= 1)


def test_trust_region_decreases_energy_with_few_batches():
    p = Counted(TrDet(2))
    X0 = np.random.default_rng(2).uniform(-1, 1, (80, 3))
    E0 = CVTObjective(TrDet(2), 80).energy(X0.ravel())
    r = cvt_trust_region(p, X0, maxiter=15)
    assert p.stats["batches"] <= 16
    assert r["f"] < E0
    assert r["f"] == pytest.approx(CVTObjective(TrDet(2), 80).energy(r["X"].ravel()))
    assert np.all(np.abs(r["X"]) <= 1)


def test_recenter_batched_preserves_images():
    p = Counted(TrDet(3))
    X = np.random.default_rng(3).uniform(-1, 1, (15, 6))
    X[:, 0] = 1.0
    Xr, moved = recenter_batched(p, X)
    assert moved.sum() >= 8
    assert np.allclose(TrDet(3).F(Xr), TrDet(3).F(X), atol=1e-8)
    assert np.all(np.abs(Xr[moved]).max(1) < np.abs(X[moved]).max(1))
    assert p.stats["batches"] == 7                # initial + 3 SQP + 3 restoration


def test_run_economical_and_auto():
    p = Counted(FinslerHadwiger())
    res = bscvt.run(p, M0=15, nref=1, method="delaunay", seed=0, verbose=0,
                    strategy="economical", lloyd_iters=10, tr_iters=15)
    assert FinslerHadwiger.inside(res.Y).all()
    assert p.stats["batches"] < 120
    res2 = bscvt.run(TrDet(2), M0=10, nref=0, seed=0, verbose=0, lloyd_iters=2,
                     alg2_iters=10)
    assert res2.params["strategy"] == "standard"     # cheap F

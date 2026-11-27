"""The PDE example (examples/user_apt): torsion by the lightning method
(numpy only) and by FreeFEM (skipped without FreeFEM)."""
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "user_apt"))
from apt import apt, torsion, torsion_rectangle  # noqa: E402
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
    T, G, err = lightning_torsion.torsion(V)
    assert abs(T / exact - 1) < 1e-10 and err < 1e-10
    check_invariances(V, T, G, 1e-10)


@pytest.mark.parametrize("t", [0.1, 0.01])
def test_lightning_thin_rectangles(t):
    V = np.array([[0, 0], [1, 0], [1, t], [0, t]])
    T, G, err = lightning_torsion.torsion(V)
    assert abs(T / torsion_rectangle(1, t) - 1) < 1e-7 and err < 1e-6
    check_invariances(V, T, G, 1e-8)


@pytest.mark.parametrize("V", [
    np.array([[-1, -0.3], [0.2, -0.9], [0.9, -0.2], [0.7, 0.6], [-0.1, 0.9], [-0.8, 0.4]]),
    np.array([[-0.5, 0], [0.5, 0], [0, 0.05]]),                          # a thin triangle
])
def test_lightning_gradient(V):
    T, G, err = lightning_torsion.torsion(V)
    assert err < 1e-6
    d = 1e-5 * np.ptp(V, 0).min()
    Gfd = fd_gradient(lambda W: lightning_torsion.torsion(W)[0], V, d)
    assert np.abs(G - Gfd).max() < 1e-5 * np.abs(G).max()


def test_lightning_tiny_edge():
    # a square with a corner cut off by an edge of length ~1e-6
    V = np.array([[0, 0], [1, 0], [1, 1], [1e-6, 1 + 5e-7], [0, 1]])
    V[2:4] -= [0, 5e-7]
    T, G, err = lightning_torsion.torsion(V)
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
    T1, G1, _ = lightning_torsion.torsion(V)
    T2, G2, _ = torsion(V)
    assert abs(T2 / T1 - 1) < 1e-4
    assert np.abs(G1 - G2).max() < 1e-3 * np.abs(G1).max()


@pytest.mark.parametrize("solver", ["lightning", pytest.param("freefem", marks=needs_freefem)])
def test_apt_jacobian_and_bounds(solver):
    p = np.random.default_rng(3).uniform(-1, 1, 12)
    y, J = apt(p, solver=solver)
    assert 0 < y[0] <= 1 and 0 < y[1] <= 1
    assert 1 / 3 <= y[1] / (2 * y[0]) <= 2 / 3                 # Polya / Makai
    d = 1e-6
    Jfd = np.empty_like(J)
    for k in range(len(p)):
        e = np.zeros_like(p)
        e[k] = d
        Jfd[:, k] = (apt(p + e, solver=solver)[0] - apt(p - e, solver=solver)[0]) / (2 * d)
    assert np.abs(J - Jfd).max() < 1e-6 * np.abs(J).max()

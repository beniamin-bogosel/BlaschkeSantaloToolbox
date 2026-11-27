"""The PDE example (examples/user_apt): torsion by FreeFEM. Skipped without FreeFEM."""
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "user_apt"))
from apt import apt, torsion, torsion_rectangle  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FREEFEM") or shutil.which("FreeFem++-nw") or shutil.which("FreeFem++")),
    reason="FreeFEM not installed")


@pytest.mark.parametrize("V, exact", [
    (np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), torsion_rectangle(1, 1)),
    (np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]]), np.sqrt(3) / 320),
])
def test_torsion_exact_values(V, exact):
    T, G, nt = torsion(V)
    assert abs(T / exact - 1) < 1e-5
    # dilation about any point: sum_i grad_i . (V_i - c) = 4 T (T is 4-homogeneous)
    assert np.isclose(np.sum(G * (V - V.mean(0))), 4 * T, rtol=1e-10)
    assert np.allclose(G.sum(0), 0, atol=1e-10)              # translation invariance


def test_apt_jacobian_and_bounds():
    p = np.random.default_rng(3).uniform(-1, 1, 12)
    y, J = apt(p)
    assert 0 < y[0] <= 1 and 0 < y[1] <= 1
    assert 1 / 3 <= y[1] / (2 * y[0]) <= 2 / 3                 # Polya / Makai
    d = 1e-6
    Jfd = np.empty_like(J)
    for k in range(len(p)):
        e = np.zeros_like(p)
        e[k] = d
        Jfd[:, k] = (apt(p + e)[0] - apt(p - e)[0]) / (2 * d)
    assert np.abs(J - Jfd).max() < 1e-6 * np.abs(J).max()

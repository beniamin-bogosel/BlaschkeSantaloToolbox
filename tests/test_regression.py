"""Bitwise regression tests: short runs on every algorithmic path must give
exactly the recorded results (guards refactorings that must not change
behaviour, e.g. adding linear constraints).

Opt-in, machine-specific: run with BSCVT_REGRESSION=1. References are stored
per backend (native Geogram / pure Python) in tests/data/ and recorded with

    python tests/test_regression.py --record                      # native backend
    BSCVT_DISABLE_NATIVE=1 python tests/test_regression.py --record

Results depend on the BLAS, its number of threads and the platform: the runs
use one BLAS thread (threadpoolctl), and the references are only meaningful
on the machine that recorded them (not on CI).
"""
import hashlib
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "user_apt"))

import bscvt                                   # noqa: E402
from bscvt import _native                      # noqa: E402
from bscvt.problems.convex import ConvexShapes  # noqa: E402

SHORT = dict(lloyd_iters=10, alg2_iters=60, verbose=0, seed=0)


def _apt_problem():
    from apt import apt
    return bscvt.UserFunction(apt, n=16, lb=-1.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1), n_jobs=1)


CASES = {
    "trdet2_standard_spheres": lambda: bscvt.run(bscvt.TrDet(2), M0=20, nref=1, method="spheres",
                                                 strategy="standard", **SHORT),
    "trdet2_standard_delaunay": lambda: bscvt.run(bscvt.TrDet(2), M0=20, nref=1, method="delaunay",
                                                  strategy="standard", **SHORT),
    "trdet2_economical_spheres": lambda: bscvt.run(bscvt.TrDet(2), M0=20, nref=1, method="spheres",
                                                   strategy="economical", tr_iters=20, **SHORT),
    "trdet3_standard_normalized": lambda: bscvt.run(bscvt.TrDet(3), M0=20, nref=1, method="delaunay",
                                                    strategy="standard", normalize=True, **SHORT),
    "convex10_standard_delaunay": lambda: bscvt.run(ConvexShapes(10), M0=15, nref=1, method="delaunay",
                                                    strategy="standard", **SHORT),
    "apt8_economical_delaunay": lambda: bscvt.run(_apt_problem(), M0=8, nref=1, method="delaunay",
                                                  strategy="economical", tr_iters=8,
                                                  **dict(SHORT, lloyd_iters=3)),
}


def _run(name):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return CASES[name]()


def _digest(res):
    """sha1 of the samples and energies of every stage."""
    h = hashlib.sha1()
    for st in res.stages:
        h.update(np.ascontiguousarray(st["X"], dtype=float).tobytes())
        h.update(np.float64(st["energy"]).tobytes())
    return h.hexdigest()


def _backend():
    return "native" if _native.available() else "python"


def _ref_path():
    return os.path.join(HERE, "data", f"regression_{_backend()}.txt")


def _load_refs():
    p = _ref_path()
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return dict(line.split() for line in fh if line.strip())


@pytest.mark.skipif(os.environ.get("BSCVT_REGRESSION") != "1", reason="opt-in: BSCVT_REGRESSION=1")
@pytest.mark.parametrize("name", sorted(CASES))
def test_bitwise_regression(name):
    refs = _load_refs()
    if name not in refs:
        pytest.skip(f"no reference for {name} ({_backend()} backend): record with --record")
    pytest.importorskip("threadpoolctl")
    assert _digest(_run(name)) == refs[name]


if __name__ == "__main__" and "--record" in sys.argv:
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(_ref_path(), "w") as fh:
        for name in sorted(CASES):
            d = _digest(_run(name))
            fh.write(f"{name} {d}\n")
            print(name, d)
    print("written", _ref_path())

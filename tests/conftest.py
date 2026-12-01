"""Test-suite resource limits: the tests use at most 4 cores.

The test process runs one BLAS thread (OpenBLAS/MKL would otherwise start one
thread per core), set before numpy is imported and inherited by the worker
processes of the tests that spawn them (at most 2, tests/test_user.py), so a
run uses at most 3 cores. A value of at most 4 already set in the environment
is kept; larger values are lowered to 1.
"""
import os

MAX_CORES = 4
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    try:
        ok = 1 <= int(os.environ.get(_var, "")) <= MAX_CORES
    except ValueError:
        ok = False
    if not ok:
        os.environ[_var] = "1"

try:                                    # if numpy was imported before this file
    from threadpoolctl import threadpool_limits
    _limits = threadpool_limits(limits=int(os.environ["OMP_NUM_THREADS"]))
except ImportError:                     # optional dependency
    pass

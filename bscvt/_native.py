"""Loader for the optional native backend (native/bscvt_native.cpp, Geogram).

The shared library is looked up in $BSCVT_NATIVE_LIB, then next to this file.
Build it with
    cmake -S native -B build/native [-DGEOGRAM_ROOT=/path/to/geogram]
    cmake --build build/native
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_lib = None
_error = None


def _candidates():
    env = os.environ.get("BSCVT_NATIVE_LIB")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    ext = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    yield here / f"libbscvt_native{ext}"
    yield here / f"bscvt_native{ext}"


def _load():
    global _lib, _error
    if _lib is not None or _error is not None:
        return _lib
    if os.environ.get("BSCVT_DISABLE_NATIVE"):
        _error = "disabled by BSCVT_DISABLE_NATIVE"
        return None
    for path in _candidates():
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                dp = ctypes.POINTER(ctypes.c_double)
                ub = ctypes.POINTER(ctypes.c_ubyte)
                lib.bscvt_clipped_voronoi_flags.argtypes = [
                    ctypes.c_int, dp, dp, dp, dp, dp, ub, ctypes.c_int]
                lib.bscvt_clipped_voronoi_flags.restype = ctypes.c_int
                _lib = lib
                return _lib
            except OSError as e:          # e.g. libgeogram not found
                _error = f"{path}: {e}"
                return None
    _error = "native library not found"
    return None


def available():
    return _load() is not None


def status():
    _load()
    return "available" if _lib is not None else _error


def clipped_voronoi_raw(U, box, flags=None, use_flags=True):
    """U: (n,2) distinct points. Returns (area, S, E) or None on failure.

    flags: optional uint8 array (n,) of mirror flags, overwritten with the
    flags actually used. If use_flags, its content is used as the initial
    guess (the first triangulation is skipped).
    """
    lib = _load()
    if lib is None:
        return None
    U = np.ascontiguousarray(U, dtype=np.float64)
    n = len(U)
    b = np.ascontiguousarray(box, dtype=np.float64)
    area = np.empty(n)
    S = np.empty((n, 2))
    E = np.empty(n)
    dp = ctypes.POINTER(ctypes.c_double)
    if flags is not None:
        assert flags.dtype == np.uint8 and flags.shape == (n,) and flags.flags.c_contiguous
        fp, use = flags.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), int(bool(use_flags))
    else:
        fp, use = None, 0
    code = lib.bscvt_clipped_voronoi_flags(
        n, U.ctypes.data_as(dp), b.ctypes.data_as(dp), area.ctypes.data_as(dp),
        S.ctypes.data_as(dp), E.ctypes.data_as(dp), fp, use)
    if code != 0:
        return None
    return area, S, E

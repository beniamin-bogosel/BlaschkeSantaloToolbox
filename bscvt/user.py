"""Connecting a user-supplied function to the toolbox.

The user provides a per-sample function

    f(x) -> (y, J)        x: (n,) parameters in [lb, ub],  y: (2,),  J: (2, n)

(or f(x) -> y with jac=False; the Jacobian is then approximated by central
differences, 2n extra evaluations per sample). UserFunction turns it into a
bscvt Problem: the toolbox calls it on batches of samples, possibly in
parallel on the local cores, caches the results, and turns failures into
rejected samples.

    import bscvt
    from mycode import f                      # module-level function (picklable)

    p = bscvt.UserFunction(f, n=24, lb=-1, ub=1, n_jobs=4)
    bscvt.diagnose(p)                         # timing, Jacobian check, smoothness
    res = bscvt.run(p, M0=20, nref=2)
    print(p.stats)                            # evaluations, batches, cache hits, failures

Contract for f:
  * it is called with x inside the box only;
  * it returns finite y (and J); a failure is reported by raising an
    exception or returning non-finite values: the sample is then marked as
    failed (y = NaN), which the algorithms treat like an image outside the
    bounding box (the corresponding move is rejected);
  * identical inputs give identical outputs (results are cached);
  * for n_jobs > 1 it must be picklable: define it at module level (not a
    lambda or a closure) and guard the script with if __name__ == "__main__".

Non-smooth functionals (optional). Quantities such as the inradius, the
circumradius, the diameter or a multiple eigenvalue are maxima/minima of
smooth pieces; at the boundary of the diagram many pieces are tied and the
projections of the algorithms stall (docs/investigations.tex). The user can
then provide a smoothed version, f(x, s) with a smoothing parameter s
(e.g. the exponent of power means replacing max/min), and pass

    p = bscvt.UserFunction(f, n, ..., smoothing=200)          # or [50, 200, 800]

The algorithms use f(x, s) (one value per multigrid level, the last one
repeated); f(x, None) must return the exact values, which are used for the
final images (Result.Y, Result.boundary()): every reported point is an exact
point of the diagram, only the optimization used the smoothed map.
"""
import multiprocessing as mp
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.reduction import ForkingPickler
from pickle import PicklingError

import numpy as np

from .problem import Problem


def _call(f, x, jac, n, smoothed=False, s=None):
    """Evaluate f at one sample; returns (y, J, error message or None)."""
    try:
        out = f(x, s) if smoothed else f(x)
        if jac:
            y, J = out
            y = np.asarray(y, float).reshape(2)
            J = np.asarray(J, float).reshape(2, n)
        else:
            y, J = np.asarray(out, float).reshape(2), None
        if not np.all(np.isfinite(y)) or (J is not None and not np.all(np.isfinite(J))):
            return None, None, "non-finite output"
        return y, J, None
    except Exception as e:                      # noqa: BLE001 - user code
        return None, None, f"{type(e).__name__}: {e}"


def _call_chunk(f, Xc, jac, n, smoothed=False, s=None):
    return [_call(f, x, jac, n, smoothed, s) for x in Xc]


class UserFunction(Problem):
    """Problem defined by a per-sample user function f(x) -> (y, J).

    n, lb, ub: parameter box; box: optional bounding box of F(X).
    lincon: optional (A, b), linear constraints A x <= b on every sample
      (in addition to the box; see bscvt.feasible).
    jac: f returns (y, J) (True) or only y (False).
    n_jobs: number of worker processes (1: evaluate in this process).
    cache: memoize results by exact parameter value (cache_size entries).
    serial_below: batches smaller than this are evaluated in this process
      (avoids the overhead of the pool for small batches). Default: 4 n_jobs
      while evaluations are cheap, 2 once an evaluation is measured to take
      more than 2 ms (e.g. a PDE solver: every batch is then parallel).
    mp_context: start method of the worker processes; default "spawn"
      (portable, the default on macOS and Windows): fork() from a
      multi-threaded process (numpy/BLAS, native libraries) can deadlock.
      Spawned workers import f by module and name, so f must be defined at
      module level in an importable module (or in the __main__ script,
      guarded by if __name__ == "__main__").
    smoothing: None (default: f(x)), or a smoothing parameter s, or a list of
      them (one per multigrid level, the last one repeated): f is then called
      as f(x, s) and f(x, None) must give the exact values (see the module
      docstring). set_level(k) selects the value of level k, set_level(None)
      the exact function (done by bscvt.run after the last level).
    """

    def __init__(self, f, n, lb=0.0, ub=1.0, box=None, jac=True, n_jobs=1,
                 cache=True, cache_size=500000, serial_below=None,
                 name=None, sampler=None, mp_context=None, smoothing=None, lincon=None):
        self.f, self.n, self.lb, self.ub, self.box = f, int(n), lb, ub, box
        self.lincon = lincon
        self.jac = jac
        self.n_jobs = max(1, int(n_jobs))
        self.cache_on, self.cache_size = cache, cache_size
        self.serial_below = serial_below          # None: chosen from the measured cost
        self.name = name or getattr(f, "__name__", "user function")
        self._sampler = sampler
        self._cache = OrderedDict()
        self._pool = None
        self.mp_context = mp_context or "spawn"
        self.stats = dict(evaluations=0, batches=0, cache_hits=0, failures=0,
                          time_eval=0.0)
        self.failure_log = []
        self.smoothing = None
        if smoothing is not None:
            sched = smoothing if np.ndim(smoothing) > 0 else [smoothing]
            self.smoothing = [None if v is None else float(v) for v in sched]
        self.s = self.smoothing[0] if self.smoothing else None

    # -- smoothing (optional) ------------------------------------------------
    def set_level(self, k):
        """Smoothing parameter of multigrid level k (None: exact function)."""
        if self.smoothing is None:
            return
        self.s = None if k is None else self.smoothing[min(k, len(self.smoothing) - 1)]

    def _key(self, x):
        return x.tobytes() if self.smoothing is None else (self.s, x.tobytes())

    # -- Problem interface -------------------------------------------------
    def F_and_jac(self, X):
        if not self.jac:
            return Problem.F_and_jac(self, X)      # finite differences of F
        Y, J = self._evaluate(np.asarray(X, float), need_jac=True)
        return Y, J

    def F(self, X):
        return self._evaluate(np.asarray(X, float), need_jac=False)[0]

    def sample(self, M, rng=None):
        if self._sampler is not None:
            return np.asarray(self._sampler(M, np.random.default_rng(rng)), float)
        return Problem.sample(self, M, rng)

    # -- evaluation ----------------------------------------------------------
    def _evaluate(self, X, need_jac):
        X = np.atleast_2d(X)
        M = len(X)
        Y = np.full((M, 2), np.nan)
        J = np.zeros((M, 2, self.n)) if need_jac else None
        todo = []
        for i, x in enumerate(X):
            hit = self._cache.get(self._key(x)) if self.cache_on else None
            if hit is not None and (hit[1] is not None or not need_jac or not self.jac):
                self.stats["cache_hits"] += 1
                self._cache.move_to_end(self._key(x))
                if hit[0] is not None:
                    Y[i] = hit[0]
                    if need_jac and hit[1] is not None:
                        J[i] = hit[1]
            else:
                todo.append(i)
        if todo:
            t0 = time.perf_counter()
            results = self._map([X[i] for i in todo])
            self.stats["time_eval"] += time.perf_counter() - t0
            self.stats["evaluations"] += len(todo)
            self.stats["batches"] += 1
            for i, (y, Jy, err) in zip(todo, results):
                if err is not None:
                    self.stats["failures"] += 1
                    if len(self.failure_log) < 100:
                        self.failure_log.append((X[i].copy(), err))
                else:
                    Y[i] = y
                    if need_jac and Jy is not None:
                        J[i] = Jy
                if self.cache_on:
                    self._cache[self._key(X[i])] = (y, Jy)
            while self.cache_on and len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return Y, J

    def _map(self, Xs):
        sm = (self.smoothing is not None, self.s)
        if self.n_jobs == 1 or len(Xs) < self._serial_threshold():
            return [_call(self.f, x, self.jac, self.n, *sm) for x in Xs]
        try:
            if self._pool is None:
                # Check once before starting workers. Cancelling queued tasks
                # while the feeder thread fails to pickle f can hang shutdown.
                ForkingPickler.dumps(self.f)
                self._pool = ProcessPoolExecutor(
                    max_workers=self.n_jobs, mp_context=mp.get_context(self.mp_context))
            k = max(1, int(np.ceil(len(Xs) / (4 * self.n_jobs))))
            chunks = [Xs[i:i + k] for i in range(0, len(Xs), k)]
            futures = [self._pool.submit(_call_chunk, self.f, c, self.jac, self.n, *sm)
                       for c in chunks]
            out = []
            for fu in futures:
                out.extend(fu.result())
            return out
        except (BrokenProcessPool, OSError, AttributeError, TypeError, PicklingError) as e:
            # e.g. f not importable by the workers (defined interactively, a
            # lambda or a closure), or processes not allowed: go serial
            warnings.warn(f"parallel evaluation failed ({type(e).__name__}: {e}); "
                          "falling back to n_jobs=1. Define f at module level in "
                          "an importable module and guard the script with "
                          "if __name__ == '__main__'.", RuntimeWarning)
            self.close()
            self.n_jobs = 1
            return [_call(self.f, x, self.jac, self.n, *sm) for x in Xs]

    def _serial_threshold(self):
        """Batches smaller than this are evaluated in the calling process.
        Default: 4 n_jobs for cheap functions (process overhead dominates),
        2 once one evaluation is measured to cost more than 2 ms."""
        if self.serial_below is not None:
            return self.serial_below
        ev = self.stats["evaluations"]
        if ev and self.stats["time_eval"] / ev > 2e-3:
            return 2
        return 4 * self.n_jobs

    # -- housekeeping --------------------------------------------------------
    def clear_cache(self):
        self._cache.clear()

    def close(self):
        if self._pool is not None:
            try:
                self._pool.shutdown(cancel_futures=True)
            except Exception:                    # noqa: BLE001 - broken pool
                pass
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getstate__(self):                  # the pool and cache are not pickled
        d = self.__dict__.copy()
        d["_pool"] = None
        d["_cache"] = OrderedDict()
        return d

    def summary(self):
        s = self.stats
        per = s["time_eval"] / max(1, s["evaluations"])
        return (f"{self.name}: {s['evaluations']} evaluations in {s['batches']} batches "
                f"({s['time_eval']:.1f}s, {per * 1e3:.2f} ms each incl. overhead), "
                f"{s['cache_hits']} cache hits, {s['failures']} failures")


class Counted(Problem):
    """Wrap any problem to count batches and evaluations (for benchmarks).

    delay: seconds of artificial cost per evaluated sample, added to the
    reported time (not slept) to estimate the wall time for an expensive F
    evaluated with n_jobs parallel workers.
    """

    def __init__(self, base, delay=0.0, n_jobs=1):
        self.base = base
        self.n, self.lb, self.ub, self.box = base.n, base.lb, base.ub, base.box
        self.lincon = getattr(base, "lincon", None)
        self.name = getattr(base, "name", "problem") + " (counted)"
        self.delay, self.n_jobs = delay, n_jobs
        self.stats = dict(evaluations=0, batches=0, simulated_time=0.0)
        for a in ("to_original", "original_box", "d", "exact_boundary"):
            if hasattr(base, a):
                setattr(self, a, getattr(base, a))

    def _count(self, X):
        M = len(np.atleast_2d(X))
        self.stats["evaluations"] += M
        self.stats["batches"] += 1
        self.stats["simulated_time"] += self.delay * np.ceil(M / self.n_jobs)

    def set_level(self, k):
        if hasattr(self.base, "set_level"):
            self.base.set_level(k)

    def F(self, X):
        self._count(X)
        return self.base.F(X)

    def F_and_jac(self, X):
        self._count(X)
        return self.base.F_and_jac(X)

    def sample(self, M, rng=None):
        return self.base.sample(M, rng)

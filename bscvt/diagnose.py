"""Checks to run on a (user) problem before a long computation."""
import time

import numpy as np


def diagnose(problem, X=None, M=3, h=1e-6, probe=True, rng=0, verbose=True):
    """Time the evaluation, check shapes and finiteness, compare the Jacobian
    with central differences and probe the smoothness of F along a short
    segment. Returns a dict; prints a report if verbose.

    Cost: about M * (2n + 1) + 21 evaluations of F.
    """
    rng = np.random.default_rng(rng)
    lb, ub = problem.bounds()
    lincon = getattr(problem, "lincon", None)
    if lincon is not None:
        from .feasible import Feasible
        Fs = Feasible(problem)
    if X is None:
        if lincon is None:
            X = lb + (ub - lb) * (0.1 + 0.8 * rng.random((M, problem.n)))
        else:                                 # feasible, away from the constraints
            X = Fs.center + 0.8 * (Fs.sample(M, rng) - Fs.center)
    X = np.atleast_2d(np.asarray(X, float))
    rep = dict(n=problem.n, samples=len(X))

    t0 = time.perf_counter()
    Y, J = problem.F_and_jac(X)
    rep["time_per_eval"] = (time.perf_counter() - t0) / len(X)
    rep["shapes_ok"] = (Y.shape == (len(X), 2)) and (J.shape == (len(X), 2, problem.n))
    rep["finite"] = bool(np.all(np.isfinite(Y)) and np.all(np.isfinite(J)))

    # Jacobian vs central differences (relative to the largest entry)
    errs = []
    for x, Jx in zip(X, J):
        Jfd = np.empty_like(Jx)
        for k in range(problem.n):
            e = np.zeros(problem.n)
            e[k] = h * max(1.0, ub[k] - lb[k])
            xp, xm = np.minimum(x + e, ub), np.maximum(x - e, lb)
            Jfd[:, k] = (problem.F(xp[None])[0] - problem.F(xm[None])[0]) / (xp[k] - xm[k])
        errs.append(np.abs(Jx - Jfd).max() / max(np.abs(Jfd).max(), 1e-300))
    rep["jacobian_rel_error"] = float(np.max(errs))

    # smoothness: F along a short segment, compared with its quadratic fit
    if probe:
        x0 = X[0]
        d = rng.standard_normal(problem.n)
        d /= np.linalg.norm(d)
        delta = 1e-2 * np.min(ub - lb)
        t = np.linspace(-1, 1, 21)
        if lincon is None:
            P = np.clip(x0 + delta * t[:, None] * d, lb, ub)
        else:                                 # shorten the segment to stay feasible
            s = min(Fs.max_step(x0, delta * d)[0], Fs.max_step(x0, -delta * d)[0])
            P = x0 + s * delta * t[:, None] * d
        Yp = problem.F(P)
        noise = []
        for c in range(2):
            coef = np.polyfit(t, Yp[:, c], 2)
            res = Yp[:, c] - np.polyval(coef, t)
            scale = max(np.ptp(Yp[:, c]), 1e-300)
            noise.append(np.abs(res).max() / scale)
        rep["nonsmoothness"] = float(max(noise))

    if verbose:
        print(f"diagnose: n = {problem.n}, {len(X)} samples")
        print(f"  time per evaluation (F and J): {rep['time_per_eval'] * 1e3:.3g} ms")
        print(f"  output shapes ok: {rep['shapes_ok']}, finite: {rep['finite']}")
        e = rep["jacobian_rel_error"]
        print(f"  Jacobian vs finite differences: relative error {e:.2e}"
              + ("" if e < 1e-4 else "  <-- check the Jacobian"))
        if probe:
            s = rep["nonsmoothness"]
            print(f"  deviation from a quadratic along a segment: {s:.2e}"
                  + ("" if s < 1e-3 else "  <-- F may be noisy or non-smooth"))
    return rep

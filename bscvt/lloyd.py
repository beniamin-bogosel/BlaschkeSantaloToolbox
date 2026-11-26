"""Algorithm 1 (Lloyd algorithm with projection)."""
import time

import numpy as np

from .projection import project
from .voronoi import clipped_voronoi


def lloyd(problem, X0, box=None, maxiter=1000, tol=1e-4, eps=1e-3,
          verbose=0, print_every=10):
    """Replace each sample by a solution of (2.7) with c = centroid of its cell.

    Stops when max_i |F(x_i^new) - F(x_i)| < tol or after maxiter iterations.
    Returns dict(X, nit, history) with history rows (it, energy, max move, time).
    """
    box = box if box is not None else problem.box
    X = np.array(X0, float, copy=True)
    hist = []
    t0 = time.perf_counter()
    Y = problem.F(X)
    cache = {}
    for k in range(maxiter):
        v = clipped_voronoi(Y, box, cache=cache)
        Xn = project(problem, X, v["centroid"], eps=eps)
        Yn = problem.F(Xn)
        out = ~((Yn[:, 0] > box[0]) & (Yn[:, 0] < box[1])
                & (Yn[:, 1] > box[2]) & (Yn[:, 1] < box[3]))
        if out.any():                       # keep samples whose image would leave D
            Xn[out], Yn[out] = X[out], Y[out]
        move = np.sqrt(np.sum((Yn - Y) ** 2, 1)).max()
        hist.append((k, v["G"], move, time.perf_counter() - t0))
        if verbose and k % print_every == 0:
            print(f"  lloyd it {k:4d}  E = {v['G']:.8f}  max move = {move:.2e}")
        X, Y = Xn, Yn
        if move < tol:
            break
    hist.append((len(hist), clipped_voronoi(Y, box)["G"], 0.0,
                 time.perf_counter() - t0))
    return dict(X=X, nit=len(hist) - 1, history=np.array(hist))

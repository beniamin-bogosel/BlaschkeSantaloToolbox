"""Algorithm 3 (Blaschke-Santalo multi-grid approximation)."""
import time

import numpy as np

from .lloyd import lloyd
from .objective import CVTObjective
from .optim import active_set_lbfgs
from .projection import recenter
from .refine import refine_delaunay, refine_spheres


def optimize(problem, X, box, lloyd_iters=50, alg2_iters=1000, m=15,
             verbose=0):
    """Run q1 Lloyd iterations followed by Algorithm 2."""
    t0 = time.perf_counter()
    info = {}
    if lloyd_iters > 0:
        rl = lloyd(problem, X, box, maxiter=lloyd_iters, verbose=verbose)
        X = rl["X"]
        info["lloyd_nit"] = rl["nit"]
        info["lloyd_history"] = rl["history"]
    obj = CVTObjective(problem, X.shape[0], box)
    r = active_set_lbfgs(obj, X.ravel(), problem.lb, problem.ub, m=m,
                         maxiter=alg2_iters, verbose=verbose, print_every=200)
    X = obj.unpack(r["x"]).copy()
    info.update(alg2_nit=r["nit"], alg2_nfev=r["nfev"], alg2_message=r["message"],
                alg2_history=r["history"], energy=r["f"],
                time=time.perf_counter() - t0)
    return X, info


def multigrid(problem, X0, nref=3, method="spheres", box=None, nadd=5,
              radius_factor=0.25, delaunay_range=(0.5, 1.5), lloyd_iters=50,
              alg2_iters=1000, recenter_before_refine=True, m=15, verbose=1):
    """Algorithm 3. Returns a list of stages, each a dict with X, energy, ...

    method: "spheres" (refinement (a), with re-centering (4.1)) or
            "delaunay" (refinement (b)).
    """
    box = box if box is not None else problem.box
    stages = []

    def log(msg):
        if verbose:
            print(msg, flush=True)

    X, info = optimize(problem, np.asarray(X0, float), box, lloyd_iters,
                       alg2_iters, m)
    stages.append(dict(X=X, M=len(X), refine={}, **info))
    log(f"stage 0: M = {len(X):5d}  E = {info['energy']:.6f}  ({info['time']:.1f}s)")

    for k in range(1, nref + 1):
        t0 = time.perf_counter()
        rinfo = {}
        if method == "spheres":
            if recenter_before_refine:
                X, moved = recenter(problem, X)
                rinfo["recentered"] = int(moved.sum())
            X, ri = refine_spheres(problem, X, nadd=nadd, factor=radius_factor)
        elif method == "delaunay":
            X, ri = refine_delaunay(problem, X, *delaunay_range)
        else:
            raise ValueError(method)
        Y = problem.F(X)
        keep = ((Y[:, 0] > box[0]) & (Y[:, 0] < box[1]) & (Y[:, 1] > box[2])
                & (Y[:, 1] < box[3]) & np.all(np.isfinite(Y), axis=1))
        if not keep.all():
            X = X[keep]
            ri["n_outside_box"] = int((~keep).sum())
        rinfo.update(ri, time=time.perf_counter() - t0)
        X, info = optimize(problem, X, box, lloyd_iters, alg2_iters, m)
        stages.append(dict(X=X, M=len(X), refine=rinfo, **info))
        log(f"stage {k}: M = {len(X):5d}  E = {info['energy']:.6f}  "
            f"({rinfo['time']:.1f}s refine + {info['time']:.1f}s optimize)  {ri}")
    return stages

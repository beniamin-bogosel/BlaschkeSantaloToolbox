"""Algorithm 3 (Blaschke-Santalo multi-grid approximation)."""
import time

import numpy as np

from .economical import cvt_trust_region, lloyd_linearized, recenter_batched
from .lloyd import lloyd
from .objective import CVTObjective
from .optim import active_set_lbfgs
from .projection import recenter
from .refine import refine_delaunay, refine_spheres


def optimize(problem, X, box, lloyd_iters=50, alg2_iters=1000, m=15,
             verbose=0, strategy="standard", tr_iters=100):
    """Run q1 Lloyd iterations followed by Algorithm 2.

    strategy "standard": Lloyd with full projections and Algorithm 2 with the
    exact F (best for cheap F); "economical": linearized Lloyd and the
    trust-region linearized CVT, one batch of evaluations per iteration
    (for expensive F; tr_iters outer iterations).
    """
    t0 = time.perf_counter()
    info = {}
    if strategy == "economical":
        Y = J = None
        if lloyd_iters > 0:
            rl = lloyd_linearized(problem, X, box, maxiter=lloyd_iters, verbose=verbose)
            X, Y, J = rl["X"], rl["Y"], rl["J"]
            info["lloyd_nit"] = rl["nit"]
            info["lloyd_history"] = rl["history"]
        r = cvt_trust_region(problem, X, box, maxiter=tr_iters, m=m,
                             verbose=verbose, Y=Y, J=J)
        info.update(alg2_nit=r["nit"], alg2_nfev=r["nit"], alg2_message=r["message"],
                    alg2_history=r["history"], energy=r["f"],
                    time=time.perf_counter() - t0)
        return r["X"], info
    if strategy != "standard":
        raise ValueError(strategy)
    if lloyd_iters > 0:
        rl = lloyd(problem, X, box, maxiter=lloyd_iters, verbose=verbose)
        X = rl["X"]
        info["lloyd_nit"] = rl["nit"]
        info["lloyd_history"] = rl["history"]
    obj = CVTObjective(problem, X.shape[0], box)
    lc = getattr(problem, "lincon", None)
    if lc is None:
        lb, ub = problem.bounds()             # per-parameter bounds, repeated per sample
        M = X.shape[0]
        r = active_set_lbfgs(obj, X.ravel(), np.tile(lb, M), np.tile(ub, M), m=m,
                             maxiter=alg2_iters, verbose=verbose, print_every=200)
    else:                                     # linear constraints: active-set method
        from .optim import active_set_lbfgs_lin
        lb, ub = problem.bounds()
        n = X.shape[1]
        G = np.vstack([np.asarray(lc[0], float), np.eye(n), -np.eye(n)])
        h = np.r_[np.asarray(lc[1], float), ub, -lb]
        r = active_set_lbfgs_lin(obj, X, G, h, m=m, maxiter=alg2_iters,
                                 verbose=verbose, print_every=200)
    X = obj.unpack(r["x"]).copy()
    info.update(alg2_nit=r["nit"], alg2_nfev=r["nfev"], alg2_message=r["message"],
                alg2_history=r["history"], energy=r["f"],
                time=time.perf_counter() - t0)
    return X, info


def _set_level(problem, k):
    """Optional hook: problems with a smoothing schedule (UserFunction)."""
    if hasattr(problem, "set_level"):
        problem.set_level(k)


def multigrid(problem, X0, nref=3, method="spheres", box=None, nadd=5,
              radius_factor=0.25, delaunay_range=(0.5, 1.5), lloyd_iters=50,
              alg2_iters=1000, recenter_before_refine=True, m=15, verbose=1,
              strategy="standard", tr_iters=100, proj_maxit=None):
    """Algorithm 3. Returns a list of stages, each a dict with X, energy, ...

    method: "spheres" (refinement (a), with re-centering (4.1)) or
            "delaunay" (refinement (b)).
    strategy: "standard" or "economical" (see optimize); the economical
      strategy also re-centers with the batched SQP and limits the
      projections of the refinement to proj_maxit (default 6) batches.
    """
    eco = strategy == "economical"
    if proj_maxit is None:
        proj_maxit = 6 if eco else 100
    box = box if box is not None else problem.box
    stages = []

    def log(msg):
        if verbose:
            print(msg, flush=True)

    _set_level(problem, 0)
    X, info = optimize(problem, np.asarray(X0, float), box, lloyd_iters,
                       alg2_iters, m, strategy=strategy, tr_iters=tr_iters)
    stages.append(dict(X=X, M=len(X), refine={}, **info))
    log(f"stage 0: M = {len(X):5d}  E = {info['energy']:.6f}  ({info['time']:.1f}s)")

    for k in range(1, nref + 1):
        t0 = time.perf_counter()
        rinfo = {}
        _set_level(problem, k)
        if method == "spheres":
            if recenter_before_refine:
                X, moved = (recenter_batched(problem, X) if eco
                            else recenter(problem, X))
                rinfo["recentered"] = int(moved.sum())
            X, ri = refine_spheres(problem, X, nadd=nadd, factor=radius_factor,
                                   proj_maxit=proj_maxit)
        elif method == "delaunay":
            X, ri = refine_delaunay(problem, X, *delaunay_range, proj_maxit=proj_maxit)
        else:
            raise ValueError(method)
        Y = problem.F(X)
        keep = ((Y[:, 0] > box[0]) & (Y[:, 0] < box[1]) & (Y[:, 1] > box[2])
                & (Y[:, 1] < box[3]) & np.all(np.isfinite(Y), axis=1))
        if not keep.all():
            X = X[keep]
            ri["n_outside_box"] = int((~keep).sum())
        rinfo.update(ri, time=time.perf_counter() - t0)
        X, info = optimize(problem, X, box, lloyd_iters, alg2_iters, m,
                           strategy=strategy, tr_iters=tr_iters)
        stages.append(dict(X=X, M=len(X), refine=rinfo, **info))
        log(f"stage {k}: M = {len(X):5d}  E = {info['energy']:.6f}  "
            f"({rinfo['time']:.1f}s refine + {info['time']:.1f}s optimize)  {ri}")
    return stages

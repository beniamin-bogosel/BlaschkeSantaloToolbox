"""Section 3 of arXiv:2302.00603: (tr, det) diagrams of Sym_d([-1,1]),
d = 2, 3, 4, M = 200 samples, Algorithm 2 (variational CVT), 1000 iterations.

Uses the paper's initial samples when the MATLAB reference data are available
(see bscvt.reference), otherwise seeded random samples.

    python examples/section3.py [--maxiter 1000] [--solvers asl lbfgsb]
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import minimize

from bscvt import CVTObjective, TrDet, active_set_lbfgs
from bscvt.reference import TABLE1, has_reference, initial_samples


def run_asl(obj, x0, maxiter, m):
    return active_set_lbfgs(obj, x0, -1.0, 1.0, m=m, maxiter=maxiter)


def run_lbfgsb(obj, x0, maxiter, m):
    """scipy L-BFGS-B baseline (history energies recomputed in the callback)."""
    hist = []
    t0 = time.perf_counter()
    cnt = {"n": 0}

    def f(x):
        cnt["n"] += 1
        return obj(x)

    def cb(xk):
        hist.append((len(hist), obj.energy(xk), np.nan, cnt["n"],
                     time.perf_counter() - t0))

    r = minimize(f, x0, jac=True, method="L-BFGS-B",
                 bounds=[(-1, 1)] * x0.size, callback=cb,
                 options=dict(maxiter=maxiter, maxcor=m, maxfun=10 * maxiter,
                              ftol=1e-15, gtol=1e-10))
    return dict(x=r.x, f=r.fun, nit=r.nit, nfev=r.nfev, history=np.array(hist),
                message=str(r.message), time=time.perf_counter() - t0)


SOLVERS = {"asl": run_asl, "lbfgsb": run_lbfgsb}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--m", type=int, default=15, help="L-BFGS memory")
    ap.add_argument("--M", type=int, default=200, help="number of samples")
    ap.add_argument("--seed", type=int, default=None,
                    help="random init seed (default: paper's init if available)")
    ap.add_argument("--solvers", nargs="+", default=["asl", "lbfgsb"],
                    choices=list(SOLVERS))
    ap.add_argument("--out", default="results/section3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.seed is None and not has_reference():
        print("reference data not found: using random initial samples (seed 0)")
        args.seed = 0

    summary = {}
    for d in args.dims:
        X0, box = initial_samples(d, args.M, args.seed)
        obj = CVTObjective(TrDet(d), X0.shape[0], box)
        x0 = X0.ravel()
        summary[d] = {"E_init": obj.energy(x0), "paper_alg1": TABLE1[d][0],
                      "paper_alg2": TABLE1[d][1]}
        for name in args.solvers:
            r = SOLVERS[name](obj, x0, args.maxiter, args.m)
            x = r["x"]
            E = obj.energy(x)
            nbnd = int(np.sum((x <= -1 + 1e-9) | (x >= 1 - 1e-9)))
            print(f"d={d} {name:7s} E={E:.6f} (paper Alg2 {TABLE1[d][1]:.6f})"
                  f"  it={r['nit']} nfev={r['nfev']} time={r['time']:.1f}s"
                  f"  at-bounds={nbnd}/{x.size}  [{r['message']}]", flush=True)
            summary[d][name] = dict(E=E, nit=int(r["nit"]), nfev=int(r["nfev"]),
                                    time=r["time"], message=r["message"],
                                    at_bounds=nbnd)
            np.savez(os.path.join(args.out, f"d{d}_{name}.npz"), x=x, X0=X0,
                     box=box, history=r["history"], d=d, M=X0.shape[0])
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()

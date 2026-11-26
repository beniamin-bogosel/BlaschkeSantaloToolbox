"""Multi-start comparison of the solvers on the Section 3 (tr, det) problems.

For each d and seed: uniform random initial samples in [-1,1] (M = 200), run
each solver for maxiter iterations, record the final energy (2.4), number of
evaluations and time. When the reference data are available, the paper's
initial samples are run as well.

    python examples/multistart.py --seeds 10 --solvers asl lbfgsb
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from section3 import SOLVERS  # noqa: E402
from bscvt import CVTObjective, TrDet  # noqa: E402
from bscvt.reference import TABLE1, has_reference, initial_samples  # noqa: E402


def job(a):
    d, seed, solver, maxiter, m, M = a
    X0, box = initial_samples(d, M, None if seed < 0 else 1000 * d + seed)
    obj = CVTObjective(TrDet(d), X0.shape[0], box)
    r = SOLVERS[solver](obj, X0.ravel(), maxiter, m)
    return dict(d=d, seed=seed, solver=solver, E=obj.energy(r["x"]),
                nit=int(r["nit"]), nfev=int(r["nfev"]), time=r["time"],
                message=r["message"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--m", type=int, default=15)
    ap.add_argument("--M", type=int, default=200)
    ap.add_argument("--solvers", nargs="+", default=["asl", "lbfgsb"],
                    choices=list(SOLVERS))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/multistart.json")
    args = ap.parse_args()

    first = -1 if has_reference() else 0
    jobs = [(d, s, sol, args.maxiter, args.m, args.M)
            for d in args.dims for s in range(first, args.seeds)
            for sol in args.solvers]
    with Pool(args.procs) as pool:
        res = pool.map(job, jobs, chunksize=1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)

    for d in args.dims:
        print(f"\nd = {d}   paper: Alg1 {TABLE1[d][0]:.6f}  Alg2 {TABLE1[d][1]:.6f}")
        for sol in args.solvers:
            rr = [r for r in res if r["d"] == d and r["solver"] == sol]
            E = np.array([r["E"] for r in rr if r["seed"] >= 0])
            Ep = [r["E"] for r in rr if r["seed"] < 0]
            pinit = f"paper-init E={Ep[0]:.6f} | " if Ep else ""
            print(f"  {sol:7s} {pinit}random inits: best {E.min():.6f}  "
                  f"median {np.median(E):.6f}  worst {E.max():.6f}  | "
                  f"mean nfev {np.mean([r['nfev'] for r in rr]):.0f}  "
                  f"mean time {np.mean([r['time'] for r in rr]):.1f}s")


if __name__ == "__main__":
    main()

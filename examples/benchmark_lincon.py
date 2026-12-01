"""Benchmark of the solvers for problems with linear constraints (lincon).

Problem: the tutorial's convex polygons with N prescribed normals
(examples/tutorial/polygons.py; n = N support values, N convexity
inequalities, vectorized F). From fixed feasible samples, times

  * alg2: active_set_lbfgs_lin on the CVT energy (Algorithm 2), maxiter
    iterations: total time, time inside the objective (F, DF, Voronoi) and
    the rest (the optimizer's own work);
  * proj: projection.project (the projections of Lloyd's algorithm) towards
    the cell centroids, once.

    python examples/benchmark_lincon.py [--N 12 24 --M 20 100 --maxiter 200]
        [--save results/benchmark/lincon_ref.npz | --compare results/benchmark/lincon_ref.npz]

--save stores the iteration histories and final samples; --compare checks a
modified implementation against them (energies per iteration, final samples).
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                    # noqa: E402

import bscvt                                          # noqa: E402
from bscvt.objective import CVTObjective              # noqa: E402
from bscvt.optim import active_set_lbfgs_lin          # noqa: E402
from bscvt.projection import project                  # noqa: E402
from bscvt.voronoi import clipped_voronoi             # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tutorial"))
from ex3_polygons import Polygons                     # noqa: E402


class TimedObjective(CVTObjective):
    """CVTObjective that accumulates the time spent in its calls."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.t = 0.0

    def __call__(self, x):
        t0 = time.perf_counter()
        out = super().__call__(x)
        self.t += time.perf_counter() - t0
        return out


def case(N, M, maxiter, seed=0):
    p = Polygons(N)
    X0 = p.sample(M, seed)
    lb, ub = p.bounds()
    A, b = p.lincon
    G = np.vstack([A, np.eye(N), -np.eye(N)])
    h = np.r_[b, ub, -lb]
    obj = TimedObjective(p, M, p.box)
    t0 = time.perf_counter()
    r = active_set_lbfgs_lin(obj, X0, G, h, maxiter=maxiter)
    t_alg2 = time.perf_counter() - t0
    X = r["x"].reshape(M, N)
    # projections towards the centroids of the final cells (one call)
    v = clipped_voronoi(p.F(X), p.box)
    t0 = time.perf_counter()
    Xp = project(p, X, v["centroid"])
    t_proj = time.perf_counter() - t0
    return dict(N=N, M=M, t_alg2=t_alg2, t_fun=obj.t, nfev=r["nfev"], nit=r["nit"],
                f=r["f"], hist=r["history"][:, 1], X=X, Xp=Xp, t_proj=t_proj,
                viol=max(np.max(X @ A.T - b), np.max(Xp @ A.T - b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[12, 24])
    ap.add_argument("--M", type=int, nargs="+", default=[20, 100])
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()
    print(f"native Voronoi backend: {bscvt._native.status()}")
    ref = dict(np.load(args.compare)) if args.compare else None
    out = {}
    print(f"{'N':>3} {'M':>4} {'it':>4} {'nfev':>5} {'alg2 [s]':>9} {'in F+Vor':>9} "
          f"{'rest':>8} {'proj [s]':>9}  {'energy':>12}  {'violation':>9}")
    for N in args.N:
        for M in args.M:
            c = case(N, M, args.maxiter)
            key = f"N{N}_M{M}"
            print(f"{N:3d} {M:4d} {c['nit']:4d} {c['nfev']:5d} {c['t_alg2']:9.2f} {c['t_fun']:9.2f} "
                  f"{c['t_alg2'] - c['t_fun']:8.2f} {c['t_proj']:9.2f}  {c['f']:.10f}  {c['viol']:9.1e}")
            for k in ("hist", "X", "Xp"):
                out[f"{key}_{k}"] = c[k]
            if ref is not None:
                h0, h1 = ref[f"{key}_hist"], c["hist"]
                k = min(len(h0), len(h1))
                d = np.abs(h0[:k] - h1[:k]) / np.abs(h0[:k])
                first = int(np.argmax(d > 1e-10)) if (d > 1e-10).any() else k
                print(f"      vs reference: iterations {len(h0) - 1} -> {len(h1) - 1}; energies agree "
                      f"(rel. 1e-10) for the first {first} iterations; final energy "
                      f"{h0[-1]:.10f} -> {h1[-1]:.10f}; |X - X_ref| = "
                      f"{np.abs(ref[f'{key}_X'] - c['X']).max():.1e}")
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        np.savez(args.save, **out)
        print("saved", args.save)


if __name__ == "__main__":
    main()

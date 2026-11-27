"""Batches of evaluations needed by Algorithm 3: "standard" vs "economical".

    python examples/benchmark_strategies.py --case trdet2 --strategy economical

Cases: trdet2 (exact boundary), fh (Finsler-Hadwiger, exact boundary),
convex (Section 5, n = 50), apw (user function, hulls of 12 points).
Writes results/benchmark/<case>_<strategy>.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import bscvt
from bscvt.problems import ConvexShapes, FinslerHadwiger, TrDet
from bscvt.user import Counted

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "user_apw"))


def make(case):
    """(problem, run options, reference boundary or None)"""
    if case == "trdet2":
        p = TrDet(2)
        return Counted(p), dict(M0=30, nref=3, method="spheres"), p.reference_boundary(2000)
    if case == "fh":
        p = FinslerHadwiger()
        return Counted(p), dict(M0=20, nref=3, method="delaunay"), p.exact_boundary(4000)
    if case == "convex":
        return Counted(ConvexShapes(50)), dict(M0=15, nref=3, method="spheres"), None
    if case == "apw":
        from apw import apw
        p = bscvt.UserFunction(apw, n=24, lb=-1.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1))
        return p, dict(M0=20, nref=3, method="spheres", alg2_iters=500), None
    raise ValueError(case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--strategy", required=True, choices=["standard", "economical"])
    ap.add_argument("--out", default="results/benchmark")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    p, opts, ref = make(args.case)
    t0 = time.perf_counter()
    res = bscvt.run(p, seed=0, strategy=args.strategy, verbose=1, **opts)
    wall = time.perf_counter() - t0
    st = p.stats
    row = dict(case=args.case, strategy=args.strategy, M=len(res.X),
               energy=res.energy, batches=st["batches"],
               evaluations=st["evaluations"], wall=wall,
               stages=[(s["M"], s["energy"]) for s in res.stages])
    if ref is not None:
        b = res.boundary()
        d = bscvt.distance_to_curve(b.loops[0], ref)
        row.update(hausdorff=d["hausdorff"], spacing=b.spacing, loops=len(b.loops))
    print(json.dumps(row))
    tag = os.path.join(args.out, f"{args.case}_{args.strategy}")
    res.save(tag)
    with open(tag + "_summary.json", "w") as fh:      # not tag.json (Result.save)
        json.dump(row, fh, indent=1)


if __name__ == "__main__":
    main()

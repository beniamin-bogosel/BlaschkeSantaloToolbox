"""Tutorial, example 1: a built-in problem.

(tr A, det A) for symmetric 2 x 2 matrices A with entries in [-1, 1].

    python examples/tutorial/ex1_builtin.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread (set before numpy is imported)

import matplotlib
matplotlib.use("Agg")

import bscvt
from bscvt.plotting import plot_stages
from bscvt.problems import TrDet

if __name__ == "__main__":
    p = TrDet(2)                                   # n = 3 parameters, box [-1, 1]^3
    res = bscvt.run(p, M0=30, nref=2, seed=0)      # 30 samples, 2 refinements
    print(res.summary())
    print("boundary samples:", len(res.boundary_samples()), "of", len(res.X))
    res.save("results/tutorial/ex1_trdet2")
    plot_stages(res, "results/tutorial/ex1_trdet2.png")

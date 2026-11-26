"""Template: approximate the diagram of your own map F : [lb, ub]^n -> R^2.

Example: monic cubic polynomials t^3 + a t^2 + b t + c with coefficients in
[-1, 1]; F = (discriminant, sum of squares of the roots) = (D, a^2 - 2b).

    python examples/custom_problem.py
"""
import numpy as np

import bscvt


class Cubic(bscvt.Problem):
    n = 3                 # number of parameters
    lb, ub = -1.0, 1.0    # box X = [lb, ub]^n (scalars or arrays)
    box = None            # bounding box of F(X); None: estimated from samples
    name = "cubic: (discriminant, sum of squared roots)"

    def F(self, X):       # X: (M, n) -> (M, 2)
        a, b, c = X.T
        D = 18 * a * b * c - 4 * a ** 3 * c + a ** 2 * b ** 2 - 4 * b ** 3 - 27 * c ** 2
        return np.c_[D, a ** 2 - 2 * b]

    # Optional but recommended: exact Jacobian (M, 2, n). Without it, central
    # finite differences of F are used.
    def F_and_jac(self, X):
        a, b, c = X.T
        dD = np.c_[18 * b * c - 12 * a ** 2 * c + 2 * a * b ** 2,
                   18 * a * c + 2 * a ** 2 * b - 12 * b ** 2,
                   18 * a * b - 4 * a ** 3 - 54 * c]
        dS = np.c_[2 * a, -2 * np.ones_like(a), np.zeros_like(a)]
        return self.F(X), np.stack([dD, dS], axis=1)


if __name__ == "__main__":
    p = Cubic()
    print("Jacobian check (relative error):", bscvt.check_jacobian(p))
    # the two outputs have very different ranges: normalize the bounding box
    res = bscvt.run(p, M0=30, nref=2, seed=0, normalize=True)
    print(res.summary())
    res.save("results/cubic")
    import matplotlib
    matplotlib.use("Agg")
    from bscvt.plotting import plot_stages
    plot_stages(res, "results/cubic.png")
    print("boundary samples:", len(res.boundary_samples()), "of", len(res.X))

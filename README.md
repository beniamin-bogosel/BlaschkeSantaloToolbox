# bscvt — Blaschke–Santaló diagrams via variational CVT

Open-source Python implementation of the variational Centroidal Voronoi
Tessellation method (Algorithm 2) of

> B. Bogosel, G. Buttazzo, E. Oudet, *On the numerical approximation of
> Blaschke–Santaló diagrams using Centroidal Voronoi Tessellations*,
> [arXiv:2302.00603](https://arxiv.org/abs/2302.00603).

Given a map F : X ⊂ ℝᴺ → ℝ² and M samples x₁…x_M ∈ X, the samples are moved
so that their images F(xᵢ) form a centroidal Voronoi tessellation, i.e. they are
uniformly spread over the diagram F(X). This is done by minimizing

    H(x₁,…,x_M) = Σᵢ ∫_{Vᵢ} |y − F(xᵢ)|² dy,      ∂H/∂xᵢ = 2|Vᵢ| DF(xᵢ)ᵀ (F(xᵢ) − cᵢ),

over X^M, where Vᵢ are the Voronoi cells (clipped to a bounding box) and cᵢ
their centroids. Only NumPy and SciPy are required — no MATLAB, Knitro or
Geogram.

## Installation

    pip install -e .            # library
    pip install -e ".[dev]"     # + matplotlib and pytest

### Optional native backend (Geogram)

The Voronoi computation can run in C++ on top of
[Geogram](https://github.com/BrunoLevy/geogram)'s 2D Delaunay triangulation,
4–5× faster than the default (Qhull) path for M ≈ 2000. It needs CMake and a
C++17 compiler:

    cmake -S native -B build/native                          # downloads + builds Geogram
    cmake -S native -B build/native -DGEOGRAM_ROOT=/path/to/geogram   # or use an existing build
    cmake --build build/native -j

Without `GEOGRAM_ROOT`, Geogram (tag `GEOGRAM_GIT_TAG`, default v1.9.10) is
fetched from GitHub and built as a library only (a few minutes). On Linux,
Geogram ≥ 1.9 links Intel TBB: the system TBB is used if installed
(`sudo apt install libtbb-dev`), otherwise oneTBB is built as well. Tested
with Geogram 1.8.1 (existing build) and 1.9.10 (fetched). The library keeps
an rpath to the Geogram build directory, so do not delete `build/` after
building.

The library is copied into `bscvt/` and used automatically
(`bscvt._native.status()` tells whether it was found; set
`BSCVT_DISABLE_NATIVE=1` to force the pure-Python path, or
`clipped_voronoi(..., backend="qhull")`). Results agree with the Python
implementation to machine precision.

## Quick start

```python
import numpy as np
from bscvt import TrDet, CVTObjective, active_set_lbfgs

p = TrDet(3)                                 # F(A) = (tr A, det A), A in Sym_3([-1,1])
M = 200
obj = CVTObjective(p, M)                     # bounding box defaults to the paper's
x0 = np.random.default_rng(0).uniform(-1, 1, M * p.n)
res = active_set_lbfgs(obj, x0, -1.0, 1.0, maxiter=1000)
info = obj.info(res["x"])                    # images, centroids, cell areas, energy
print(res["f"], res["message"])
```

## Contents

| module | content |
|---|---|
| `bscvt.voronoi` | Voronoi diagram clipped to a rectangle (reflection trick + `scipy.spatial.Voronoi`); exact cell areas, centroids, energies and the gradient of the CVT energy |
| `bscvt.matrices` | `TrDet(d)`: F(A) = (tr A, det A) on symmetric d×d matrices with entries in [−1,1], with Jacobian |
| `bscvt.objective` | `CVTObjective`: H = G ∘ F and its gradient |
| `bscvt.optim` | `active_set_lbfgs`: bound-constrained projected two-metric quasi-Newton method |
| `bscvt.projection` | batched projection problem (2.7) (bounded Levenberg–Marquardt) and re-centering (4.1) |
| `bscvt.lloyd` | Algorithm 1 (Lloyd with projection) |
| `bscvt.refine` | refinement around samples (spheres) or at Delaunay edge midpoints |
| `bscvt.multigrid` | Algorithm 3 (multi-grid) |
| `bscvt.reference` | optional loader for the original MATLAB results |

Working notes documenting algorithms, experiments and results:
`docs/notes.tex` (`cd docs && pdflatex -output-directory=build notes.tex`).

### The optimizer

`active_set_lbfgs` minimizes a smooth function subject to bounds
`lb ≤ x ≤ ub`. At each iterate:

1. the ε-binding set B (variables at a bound with the gradient pushing outward,
   ε = min(ε₀, ‖x − P(x − ∇f)‖)) gets a scaled projected-gradient step;
2. the free variables get an L-BFGS step, using the stored pairs restricted to
   the free set;
3. a projected Armijo backtracking search along t ↦ P(x + t d) finishes the step.

It stops on a small projected gradient, after `maxiter` iterations, or when the
objective no longer decreases at machine precision.

## Reproducing Section 3 of the paper

    python examples/section3.py          # d = 2, 3, 4, M = 200, 1000 iterations
    python examples/multistart.py        # statistics over random initializations
    python examples/plot_section3.py     # figures in results/section3/

Results at the same budget (1000 iterations) from the paper's initial samples
(energy (2.4), lower is better):

| d | paper Alg. 1 (Lloyd) | paper Alg. 2 (Knitro) | `active_set_lbfgs` | SciPy L-BFGS-B |
|---|---|---|---|---|
| 2 | 19.249278 | 19.246159 | **19.245469** | 19.247914 |
| 3 | 218.595970 | **218.479052** | 218.563215 | 218.506851 |
| 4 | 2359.898079 | 2356.123844 | **2353.698064** | 2360.627574 |

The energy is nonconvex with many local minima of nearly equal value, so
individual runs depend on the initialization (see `examples/multistart.py`).

Algorithm 3 (multi-grid, 30 initial samples, 3 refinements):

    python examples/algorithm3.py --d 3 --method spheres     # or --method delaunay

### Reference data

The original MATLAB code and results are not part of this repository. If you
have them, put them in `./reference_code/` (or point `BSCVT_REFERENCE_DIR` to
them): the examples then start from the paper's initial samples, and
`tests/test_reference.py` checks that the energies of the saved configurations
reproduce Table 1 of the paper. Without them, the examples use seeded random
initializations and the reference tests are skipped.

## Tests

    pytest

## License

MIT, see [LICENSE](LICENSE).

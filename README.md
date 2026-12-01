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
Geogram; an optional C++ backend built on Geogram speeds up large runs.

The package is meant as a toolbox: a new diagram only requires the map F
(and preferably its Jacobian) on a box of parameters, optionally cut by
linear inequalities.

**Tutorial:** [`docs/tutorial.pdf`](docs/tutorial.pdf) (source
`docs/tutorial.tex`) — the layout of the package, how to enter a new map
(bounds and linear constraints), and four quick examples
(`examples/tutorial/`).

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
import bscvt
from bscvt.problems import TrDet, ConvexShapes

res = bscvt.run(TrDet(3), M0=30, nref=3)        # Algorithm 3: 30 -> ~2500 samples
print(res.summary())
res.plot()                                      # Voronoi cells, images, centroids
res.save("tr_det_3")                            # .npz (samples) + .json (metadata)
boundary = res.boundary_samples()               # samples with images on the boundary
outline = res.boundary().loops[0]               # closed polyline of the diagram boundary
```

## Your own diagram

Define the map F on a box X = [lb, ub]ⁿ, vectorized over samples:

```python
import numpy as np
import bscvt

class Cubic(bscvt.Problem):
    n = 3                     # parameters
    lb, ub = -1.0, 1.0        # bounds (scalars or arrays)
    box = None                # bounding box of F(X); None = estimated

    def F(self, X):           # (M, n) -> (M, 2)
        a, b, c = X.T
        D = 18*a*b*c - 4*a**3*c + a**2*b**2 - 4*b**3 - 27*c**2
        return np.c_[D, a**2 - 2*b]

    # optional: def F_and_jac(self, X) -> (M, 2), (M, 2, n);
    # otherwise central finite differences are used

print(bscvt.check_jacobian(Cubic()))            # if you provide F_and_jac
res = bscvt.run(Cubic(), normalize=True)        # normalize: outputs on different scales
```

`bscvt.FunctionProblem(F, n, lb, ub, jac=None, vectorized=True)` wraps plain
functions instead. See `examples/custom_problem.py`.

### Bringing your own (possibly expensive) function

If your code computes one sample at a time — e.g. a solver — hand the
per-sample function to the toolbox:

```python
import bscvt
from mycode import f            # f(x) -> (y, J): y of shape (2,), J of shape (2, n)

p = bscvt.UserFunction(f, n=24, lb=-1, ub=1, box=(-0.1, 1.1, -0.1, 1.1), n_jobs=4)
bscvt.diagnose(p)               # timing, output shapes, Jacobian check, smoothness
res = bscvt.run(p, M0=20, nref=3)
print(p.summary())              # evaluations, batches, cache hits, failures
```

For an expensive `f`, what matters is the number of *batches* (rounds of
parallel evaluations). `run(..., strategy=...)` chooses between

* `"standard"`: Lloyd with full projections and Algorithm 2 on the exact F —
  best energies, but thousands of batches per level;
* `"economical"`: Lloyd with one linearized step per iteration, a trust-region
  variational CVT on the linear model F(x+d) ≈ F(x) + J d (Voronoi only between
  two batches) and batched re-centering — about one batch per iteration,
  9–213× fewer batches on the examples; same quality on the matrix
  examples, energies 1–3% higher on the strongly nonlinear Section 5 problem;
* `"auto"` (default): economical if one evaluation takes more than
  `cost_threshold` (1 ms) per sample.

The toolbox evaluates batches of samples (in `n_jobs` local processes),
caches results, and treats a failed evaluation (an exception or a non-finite
output) as a rejected sample. Contract: `f` is called with `x` inside the
box only, is deterministic, and is defined at module level (picklable) when
`n_jobs > 1`; `jac=False` if `f` returns only `y` (central differences are
then used). Two lessons from the examples: if your quantities are invariant
under a transformation of the parameters (scaling, translation), compute them
on normalized data; and prefer smooth quantities — maxima such as the
diameter or the inradius make F only piecewise smooth, which slows the
optimization down considerably. Examples: `examples/user_apw/` (area,
perimeter, moment of inertia of convex polygons) and `examples/user_adr/`
(area, diameter, inradius, a hard non-smooth case).

A PDE example: `examples/user_apt/` computes the torsional rigidity
T = ∫w (−Δw = 1, w = 0 on the boundary) of convex polygons with two
interchangeable solvers (`run.py --solver lightning|freefem`):

* **lightning** (default, `lightning_torsion.py`, numpy only): the harmonic
  part of w is a rational function with poles clustered at the corners
  (Gopal & Trefethen's lightning method [6]) plus "shadow" poles across the
  narrow parts of thin polygons, fitted by least squares on the boundary (polynomial part in the
  Vandermonde-with-Arnoldi basis [7]).
  T comes from the coefficients in closed form, the gradient from
  Hadamard's formula, and the maximum principle gives an error estimate.
  The fit is accepted when the bound is below 1e-4 (true relative errors
  1e-9–1e-6, also for thin polygons); 10–30 ms for hulls of 12 points,
  0.1 s for 24-gons. `tol=1e-9` for reference values.
* **freefem** (`torsion.edp`): [FreeFEM](https://freefem.org) P2 elements, one
  process per evaluation. The mesh of a reference polygon is mapped onto
  each polygon, so it moves smoothly with the vertices, and the gradient is
  the exact derivative of the discrete T. T to ~1e-5, 0.1–0.3 s per
  evaluation. The executable is found on the PATH or through the `FREEFEM`
  variable; its tests are skipped without FreeFEM.
* **fem** (`fem_torsion.py`, numpy/scipy only): P1 elements on a quality
  coarse mesh and three midpoint refinements, Richardson extrapolation in the
  mesh size from the last three levels; the gradient is the exact derivative
  of the discrete T (mesh moved by mean value coordinates), extrapolated with
  the same weights. T to ~1e-5, gradient to ~1e-4, 0.01–0.05 s per polygon
  almost independently of the number of vertices (the choice for 24–64-gons).

`examples/user_apt/convex_param.py` has three other parametrizations of
convex polygons (discrete support and gauge functions [8], sublinear networks
[9]); `param_check.py` compares them on the boundary of the (A, P, T) diagram
(see the notes): the support function with N ≈ 48 is the closest on both
sides, and needs linear constraints. `run_support.py` computes the diagram in
that parametrization with the toolbox (linear constraints, FEM solver; 159
samples in 36 min with 4 workers) and `compare_support.py` compares it with
the hull runs and the reference families. `run_support.py --param edges`
uses the edge lengths of the polygon with the same normals instead (convexity
as bounds, closure and scale eliminated, Jacobian exact at corners); in the
runs so far it gives a less accurate diagram at the same cost.

### Linear constraints on the parameters

Besides the box, a problem may require `A x ≤ b` for every sample:

```python
p = bscvt.UserFunction(f, n=48, lb=0, ub=1, lincon=(A, b), n_jobs=4)
```

(also `FunctionProblem(..., lincon=(A, b))`). Every algorithm then keeps the
samples feasible: feasible random samples (hit-and-run), exact per-sample
QPs in the projection and Gauss–Newton steps, constrained re-centering and
refinement, and `active_set_lbfgs_lin` (block-separable linear constraints)
for Algorithm 2 and the trust-region steps; see `bscvt/feasible.py`. Without
`lincon` nothing changes. The per-sample QPs are dense and run in the main
process: for n ≈ 48 they currently cost tens of ms per sample and step.

Things to know:

* **Bounding box.** The Voronoi cells are clipped to a box D ⊃ F(X). If not
  given, it is estimated from random samples with a 25% margin; images leaving
  the box are rejected during the optimization, so choose a larger box if the
  diagram touches its border.
* **Scaling.** The CVT uses the Euclidean distance in the image plane: if the
  two outputs have very different ranges, use `normalize=True` (or rescale F
  yourself, as the factor 100 in Section 5 of the paper).
* **Refinement.** `method="spheres"` (default) adds `nadd` samples around each
  sample using the pseudo-inverse of DF after re-centering; `method="delaunay"`
  adds samples realizing midpoints of Delaunay edges of the images (better when
  DF is often rank-deficient or n is large).
* **Speed.** The cost per iteration is one evaluation of F and its Jacobian
  for all samples plus one Voronoi diagram; build the native backend (below)
  for large M.

## Contents

| module | content |
|---|---|
| `bscvt.api` | `run` (Algorithm 3) and `Result` (plot, save/load, boundary samples) |
| `bscvt.problem` | `Problem` base class, `FunctionProblem`, `ScaledProblem`, `check_jacobian`, `estimate_box` |
| `bscvt.problems` | examples: `TrDet(d)`, `ConvexShapes(n)`, `FinslerHadwiger()` (see below) |
| `bscvt.geometry` | area, perimeter, first and polar moments of polygons with vertex gradients |
| `bscvt.shapes` | `RoofFloor(N)`: general convex polygons with bound constraints only (concave roof over a convex floor; vertices linear in the parameters) |
| `bscvt.voronoi` | Voronoi cells clipped to a rectangle; exact areas, centroids, CVT energy and gradient |
| `bscvt.objective` | `CVTObjective`: H = G ∘ F and its gradient (Algorithm 2) |
| `bscvt.optim` | `active_set_lbfgs`: bound-constrained projected two-metric L-BFGS; `active_set_lbfgs_lin`: block-separable linear constraints |
| `bscvt.feasible` | `Feasible` (box + `A x ≤ b`: membership, steps, projection, sampling) and the active-set QP solver `qp` |
| `bscvt.projection` | batched projection (2.7) (bounded Levenberg–Marquardt), re-centering (4.1) |
| `bscvt.lloyd` | Algorithm 1 (Lloyd with projection) |
| `bscvt.refine` | refinement around samples (spheres) or at Delaunay edge midpoints |
| `bscvt.multigrid` | Algorithm 3 driver |
| `bscvt.user` | `UserFunction`: per-sample user function → problem (batches, local process pool, cache, failures) |
| `bscvt.economical` | batch-economical algorithms: linearized Lloyd, trust-region CVT, batched re-centering |
| `bscvt.diagnose` | `diagnose`: checks before a long run (timing, shapes, Jacobian, smoothness) |
| `bscvt.boundary` | `extract_boundary` (diagram outline from the samples, Section 4.4), `distance_to_curve` |
| `bscvt.plotting` | `plot_diagram`, `plot_stages`, `plot_boundary` |
| `bscvt.reference` | optional loader for the original MATLAB results |

Tutorial: `docs/tutorial.tex` / `docs/tutorial.pdf`. Working notes
documenting algorithms, experiments and results (exploratory):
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

## Examples

| problem | diagram | parameters | reference | script |
|---|---|---|---|---|
| `TrDet(d)` | (tr A, det A), A ∈ Sym_d([−1,1]) | d(d+1)/2 | [1], Section 3 | `examples/section3.py`, `examples/algorithm3.py` |
| `ConvexShapes(n)` | (100 A/P², A²/W), convex sets with two axes of symmetry | n (default 50) | [1], Section 5 | `examples/section5.py` |
| `FinslerHadwiger()` | (Q/p², 12√3 S/p²) for triangles, Q = Σ(a−b)², p = a+b+c; exact boundary known | 2 | [2] | `examples/finsler_hadwiger.py` |
| `apw` (user code) | (4πA/P², A²/(2πW)), convex hulls of m points | 2m | — | `examples/user_apw/` |
| `adr` (user code) | (2r/D, πr²/A), convex hulls of m points; exact boundary known | 2m | [3] | `examples/user_adr/` |
| `apt` (user code, lightning or FreeFEM) | (4πA/P², 8πT/A²), T torsional rigidity, convex hulls of m points | 2m | [4, 5, 6] | `examples/user_apt/` |
| `Cubic` (template) | (discriminant, Σ roots²) of t³+at²+bt+c, a,b,c ∈ [−1,1] | 3 | — | `examples/custom_problem.py` |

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

Algorithm 3 (multi-grid, 30 initial samples, 3 refinements) and Section 5:

    python examples/algorithm3.py --d 3 --method spheres     # or --method delaunay
    python examples/section5.py                              # convex shapes, n = 50

### Reference data

The original MATLAB code and results are not part of this repository. If you
have them, put them in `./reference_code/` (or point `BSCVT_REFERENCE_DIR` to
them): the examples then start from the paper's initial samples, and
`tests/test_reference.py` checks that the energies of the saved configurations
reproduce Table 1 of the paper. Without them, the examples use seeded random
initializations and the reference tests are skipped.

## References

1. B. Bogosel, G. Buttazzo, E. Oudet, *On the numerical approximation of
   Blaschke–Santaló diagrams using Centroidal Voronoi Tessellations*, ESAIM:
   M2AN 58(1), 393–420, 2024. [arXiv:2302.00603](https://arxiv.org/abs/2302.00603)
2. B. Bogosel, *Optimal Finsler–Hadwiger inequalities*, 2025.
   [arXiv:2508.06285](https://arxiv.org/abs/2508.06285)
3. A. Delyon, A. Henrot, Y. Privat, *The missing (A, D, r) diagram*, Annales
   de l'Institut Fourier 72(5), 2022. [arXiv:2005.05749](https://arxiv.org/abs/2005.05749)
4. G. Pólya, *Two more inequalities between physical and geometrical
   quantities*, J. Indian Math. Soc. 24, 1960 (T P²/A³ ≥ 1/3 for convex sets).
5. E. Makai, *On the principal frequency of a convex membrane and related
   problems*, Czechoslovak Math. J. 9, 1959 (T P²/A³ ≤ 2/3 for convex sets).
6. A. Gopal, L. N. Trefethen, *Solving Laplace problems with corner
   singularities via rational functions*, SIAM J. Numer. Anal. 57(5),
   2074–2094, 2019.
7. P. D. Brubeck, Y. Nakatsukasa, L. N. Trefethen, *Vandermonde with Arnoldi*,
   SIAM Review 63(2), 405–415, 2021.
8. B. Bogosel, *Numerical shape optimization among convex sets*,
   arXiv:2203.06981, 2022.
9. E. Martinet, *Parametrizing convex sets using sublinear neural networks*,
   arXiv:2605.03520, 2026.

## Tests

    pytest

Bitwise regression tests of short runs (opt-in, machine-dependent; one
reference file per Voronoi backend in `tests/data/`):

    BSCVT_REGRESSION=1 pytest tests/test_regression.py
    BSCVT_REGRESSION=1 BSCVT_DISABLE_NATIVE=1 pytest tests/test_regression.py

## Authors

Beniamin Bogosel; developed with Claude (Anthropic) as a coding assistant.

## License

MIT, see [LICENSE](LICENSE).

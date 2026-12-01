"""High-level interface: approximate a Blaschke-Santalo diagram in one call.

    import bscvt
    from bscvt.problems import TrDet
    res = bscvt.run(TrDet(3), M0=30, nref=3)
    res.plot()                      # or bscvt.plotting.plot_stages(res)
    res.save("tr_det_3")            # tr_det_3.npz + tr_det_3.json
"""
import json
import time

import numpy as np

from .multigrid import multigrid
from .objective import CVTObjective
from .problem import ScaledProblem, estimate_box


class Result:
    """Stages of a run: list of dicts with X (samples), M, energy, ..."""

    def __init__(self, problem, box, stages, X0=None, params=None):
        self.problem, self.box, self.stages = problem, tuple(box), stages
        self.X0, self.params = X0, params or {}
        self._Y = None                      # final images read by load()

    @property
    def X(self):
        """Final samples (M, n)."""
        return self.stages[-1]["X"]

    @property
    def Y(self):
        """Final images F(X) (M, 2) (stored in saved results: loading a run
        does not re-evaluate F)."""
        if self._Y is not None and len(self._Y) == len(self.X):
            return self._Y
        return self.problem.F(self.X)

    @property
    def Y_original(self):
        """Final images in the coordinates of the original problem."""
        Y = self.Y
        return self.problem.to_original(Y) if hasattr(self.problem, "to_original") else Y

    @property
    def energy(self):
        return self.stages[-1]["energy"]

    def info(self, stage=-1):
        """Voronoi information (areas, centroids, energy, images) of a stage."""
        X = self.stages[stage]["X"]
        return CVTObjective(self.problem, len(X), self.box).info(X.ravel())

    def boundary_samples(self, threshold=0.05, stage=-1):
        """Indices of samples whose image is far from its cell centroid
        (relative to the cell size): candidates for the diagram boundary."""
        v = self.info(stage)
        rel = np.linalg.norm(v["Y"] - v["centroid"], axis=1) / np.sqrt(v["area"])
        return np.flatnonzero(rel > threshold)

    def boundary(self, stage=-1, alpha=1.5, original=True, **kw):
        """Boundary of the diagram from the images of a stage
        (bscvt.boundary.extract_boundary). original: in the coordinates of
        the original problem when the run was normalized."""
        from .boundary import extract_boundary
        last = stage in (-1, len(self.stages) - 1)
        Y = self.Y if last else self.problem.F(self.stages[stage]["X"])
        if original and hasattr(self.problem, "to_original"):
            Y = self.problem.to_original(Y)
        return extract_boundary(Y, alpha=alpha, **kw)

    def summary(self):
        rows = []
        for k, s in enumerate(self.stages):
            rows.append(f"stage {k}: M = {s['M']:6d}  E = {s['energy']:.8g}  "
                        f"time = {s.get('time', 0):.1f}s")
        return "\n".join(rows)

    def plot(self, stage=-1, ax=None, **kw):
        from .plotting import plot_diagram
        return plot_diagram(self.problem, self.stages[stage]["X"], self.box, ax=ax, **kw)

    def save(self, path):
        """Write path.npz (samples of all stages, final images) and
        path.json (metadata)."""
        arrays = {f"X{k}": s["X"] for k, s in enumerate(self.stages)}
        arrays["Y"] = self.Y
        if self.X0 is not None:               # not "X0": that is stage 0
            arrays["Xinit"] = self.X0
        np.savez_compressed(f"{path}.npz", box=np.array(self.box), **arrays)
        meta = dict(problem=getattr(self.problem, "name", type(self.problem).__name__),
                    box=self.box, params=self.params,
                    stages=[{k: v for k, v in s.items()
                             if isinstance(v, (int, float, str, dict))}
                            for s in self.stages])
        with open(f"{path}.json", "w") as fh:
            json.dump(meta, fh, indent=1, default=float)

    @classmethod
    def load(cls, path, problem):
        """Reload a saved run (the problem object must be supplied)."""
        dat = np.load(f"{path}.npz")
        with open(f"{path}.json") as fh:
            meta = json.load(fh)
        stages = []
        for k, sm in enumerate(meta["stages"]):
            st = dict(sm)
            st["X"] = dat[f"X{k}"]
            stages.append(st)
        # initial samples: "Xinit"; files written before this fix stored them
        # as "X0", overwriting stage 0 when run(..., X0=...) was given
        X0 = dat["Xinit"] if "Xinit" in dat.files else None
        res = cls(problem, tuple(dat["box"]), stages, X0, meta.get("params"))
        if "Y" in dat.files:
            res._Y = dat["Y"]
        return res


def run(problem, M0=30, nref=3, X0=None, box=None, seed=None, method="spheres",
        nadd=5, radius_factor=0.25, lloyd_iters=50, alg2_iters=1000, m=15,
        normalize=False, strategy="auto", tr_iters=100, cost_threshold=1e-3,
        verbose=1):
    """Approximate the diagram F(X) of `problem` (Algorithm 3).

    M0 random initial samples (or X0), then nref refinements
    (method "spheres" with re-centering, or "delaunay"); each level runs
    lloyd_iters Lloyd iterations and alg2_iters iterations of the variational
    CVT optimization. box: bounding box of the diagram (default:
    problem.box, else estimated from random samples).
    normalize: map the box to [0, 1]^2 before computing the CVT (recommended
    when the two outputs have very different scales); the result then holds a
    ScaledProblem, and plots / Result.Y_original use the original coordinates.
    strategy: "standard" (Lloyd with full projections + Algorithm 2: best
    energies, many batches of evaluations), "economical" (linearized Lloyd +
    trust-region linearized CVT + batched re-centering: about one batch per
    iteration, for expensive F), or "auto": economical if one evaluation of
    F and DF takes more than cost_threshold seconds per sample (measured on
    the initial samples).
    """
    t0 = time.perf_counter()
    X0 = problem.sample(M0, seed) if X0 is None else np.asarray(X0, float)
    if getattr(problem, "lincon", None) is not None:
        from .feasible import Feasible
        if not Feasible(problem).contains(X0).all():
            raise ValueError("initial samples violate the linear constraints (problem.lincon)")
    if box is None:
        box = problem.box
    if box is None:
        box = estimate_box(problem, X=X0, rng=seed)
        if verbose:
            print(f"estimated bounding box: {tuple(round(b, 4) for b in box)}")
    if normalize:
        problem, box = ScaledProblem(problem, box), (0.0, 1.0, 0.0, 1.0)
    t_eval = time.perf_counter()
    Y0, _ = problem.F_and_jac(X0)
    t_eval = (time.perf_counter() - t_eval) / max(1, len(X0))
    if strategy == "auto":
        strategy = "economical" if t_eval > cost_threshold else "standard"
        if verbose:
            print(f"{t_eval * 1e3:.3g} ms per evaluation: strategy '{strategy}'")
    if not CVTObjective(problem, len(X0), box).inside(Y0):
        raise ValueError("images of the initial samples are not inside the box "
                         f"{box}; choose a larger box")
    params = dict(M0=len(X0), nref=nref, seed=seed, method=method, nadd=nadd,
                  normalize=bool(normalize), strategy=strategy, tr_iters=tr_iters,
                  time_per_eval=t_eval,
                  radius_factor=radius_factor, lloyd_iters=lloyd_iters,
                  alg2_iters=alg2_iters, m=m)
    stages = multigrid(problem, X0, nref=nref, method=method, box=box, nadd=nadd,
                       radius_factor=radius_factor, lloyd_iters=lloyd_iters,
                       alg2_iters=alg2_iters, m=m, verbose=verbose,
                       strategy=strategy, tr_iters=tr_iters)
    for s in stages:
        for k in ("lloyd_history", "alg2_history"):
            s.pop(k, None)
    if getattr(problem, "smoothing", None) is not None or \
            getattr(getattr(problem, "base", None), "smoothing", None) is not None:
        # optimized with a smoothed map: report exact images and energy
        params["smoothing"] = getattr(problem, "smoothing", None) or problem.base.smoothing
        problem.set_level(None)
        X = stages[-1]["X"]
        stages[-1]["energy_smoothed"] = stages[-1]["energy"]
        try:
            stages[-1]["energy"] = float(CVTObjective(problem, len(X), box).energy(X.ravel()))
        except ValueError:                      # an exact image outside the box
            stages[-1]["energy"] = float("nan")
        if verbose:
            print(f"exact images: E = {stages[-1]['energy']:.6f} "
                  f"(smoothed map: {stages[-1]['energy_smoothed']:.6f})")
    if verbose:
        print(f"total time {time.perf_counter() - t0:.1f}s")
    return Result(problem, box, stages, X0, params)

"""Algorithms economical in batches of evaluations (for expensive F).

For an expensive user function the cost is the number of *batches* (rounds of
evaluations of F and DF at all active samples, run in parallel), while the
Voronoi geometry between two batches is essentially free. At the current
samples y_i = F(x_i) and J_i = DF(x_i) are known, and
    F(x_i + d_i) ~ y_i + J_i d_i.
The algorithms below optimize with this linear model and evaluate F once per
outer iteration:

  lloyd_linearized   one Gauss-Newton step towards the cell centroids per
                     Lloyd step (1 batch per step)
  cvt_trust_region   variational CVT: minimize G(y + J d) over steps d within
                     the bounds and per-sample trust radii (Voronoi only), then
                     1 batch; per-sample acceptance from the model error,
                     global acceptance from the energy
  recenter_batched   re-centering (4.1) as an SQP on all samples at once: a
                     small LP per sample on the linear model, 1 batch per round
  gauss_newton_step  the shared building block: bounded, damped Gauss-Newton
                     steps for all samples
"""
import time

import numpy as np
from scipy.optimize import linprog

from .optim import active_set_lbfgs
from .voronoi import clipped_voronoi


def _bounds(problem, n):
    lb = np.broadcast_to(np.asarray(problem.lb, float), (n,))
    ub = np.broadcast_to(np.asarray(problem.ub, float), (n,))
    return lb, ub


def _inside(Y, box):
    x0, x1, y0, y1 = box
    return (np.all(np.isfinite(Y), axis=1) & (Y[:, 0] > x0) & (Y[:, 0] < x1)
            & (Y[:, 1] > y0) & (Y[:, 1] < y1))


def _spacing(Y):
    from scipy.spatial import cKDTree
    if len(Y) < 2:
        return 1.0
    return float(np.median(cKDTree(Y).query(Y, k=2)[0][:, 1]))


def gauss_newton_step(J, r, lo, hi, mu=1e-10, passes=5, lin=None):
    """Steps d (M, n) approximately minimizing |J_i d_i - r_i|^2 + mu |d_i|^2
    subject to lo <= d <= hi, for all samples at once.

    Minimum-norm solution of the (damped) normal equations on the free
    variables; variables leaving [lo, hi] are fixed at the bound and the step
    is recomputed (a few passes of an active-set strategy).
    lin = (A, S): additional linear constraints A d_i <= S_i (S: (M, q), the
    slacks b - A x_i); each step is then the exact solution of a small QP
    (bscvt.feasible.qp, started from d = 0, which must be feasible)."""
    if lin is not None:
        return _gauss_newton_step_lin(J, r, lo, hi, mu, *lin)
    M, k, n = J.shape
    d = np.zeros((M, n))
    free = np.ones((M, n), bool)
    I = np.eye(k)
    for _ in range(passes):
        Jf = J * free[:, None, :]
        rr = r - np.einsum("mkn,mn->mk", J, np.where(free, 0.0, d))
        scale = np.einsum("mkn,mkn->m", Jf, Jf)
        A = np.einsum("mkn,mln->mkl", Jf, Jf) + (mu * scale + 1e-300)[:, None, None] * I
        with np.errstate(all="ignore"):
            lam = np.linalg.solve(A, rr[..., None])[..., 0]
        lam = np.where(np.isfinite(lam) & (scale > 0)[:, None], lam, 0.0)
        dn = np.einsum("mkn,mk->mn", Jf, lam)
        d = np.where(free, dn, d)
        out = (d < lo) | (d > hi)
        if not out.any():
            break
        d = np.clip(d, lo, hi)
        free &= ~out
    return np.clip(d, lo, hi)


def _gauss_newton_step_lin(J, r, lo, hi, mu, A, S):
    from .feasible import qp
    M, k, n = J.shape
    lo = np.broadcast_to(lo, (M, n))
    hi = np.broadcast_to(hi, (M, n))
    I = np.eye(n)
    G = np.vstack([A, I, -I])
    d = np.zeros((M, n))
    for i in range(M):
        scale = np.sum(J[i] * J[i])
        if not np.isfinite(scale) or scale == 0:
            continue
        H = J[i].T @ J[i] + max(mu, 1e-8) * scale * I       # rank-2 J'J: keep H well conditioned
        g = -J[i].T @ r[i]
        h = np.r_[np.maximum(S[i], 0.0), hi[i], -lo[i]]
        d[i] = qp(H, g, G, h, np.zeros(n))[0]
    return np.clip(d, lo, hi)


def _lin(problem, X):
    """(A, slacks b - A x_i) for gauss_newton_step, or None."""
    lc = getattr(problem, "lincon", None)
    if lc is None:
        return None
    A, b = np.asarray(lc[0], float), np.asarray(lc[1], float)
    return A, b - X @ A.T


# ---------------------------------------------------------------------------
def lloyd_linearized(problem, X0, box=None, maxiter=50, tol=1e-4, delta0=0.25,
                     verbose=0):
    """Lloyd's algorithm with one linearized projection per step.

    Each step: Voronoi centroids c_i of the images (free), bounded
    Gauss-Newton step towards c_i within a per-sample step limit, one batch
    of evaluations; a sample moves only if its image gets closer to its
    centroid (otherwise its step limit is halved)."""
    box = box if box is not None else problem.box
    X = np.array(X0, float, copy=True)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    Y, J = problem.F_and_jac(X)
    lim = np.full(M, delta0) * np.max(ub - lb)
    hist = []
    t0 = time.perf_counter()
    for k in range(maxiter):
        v = clipped_voronoi(Y, box)
        c = v["centroid"]
        lo = np.maximum(lb - X, -lim[:, None])
        hi = np.minimum(ub - X, lim[:, None])
        d = gauss_newton_step(J, c - Y, lo, hi, lin=_lin(problem, X))
        Xn = np.clip(X + d, lb, ub)
        Yn, Jn = problem.F_and_jac(Xn)
        ok = _inside(Yn, box) & (np.linalg.norm(Yn - c, axis=1)
                                 < np.linalg.norm(Y - c, axis=1))
        move = np.linalg.norm(Yn - Y, axis=1)
        move = float(move[ok].max()) if ok.any() else 0.0
        X[ok], Y[ok], J[ok] = Xn[ok], Yn[ok], Jn[ok]
        lim = np.where(ok, np.minimum(2 * lim, np.max(ub - lb)), 0.5 * lim)
        hist.append((k, v["G"], move, int(ok.sum()), time.perf_counter() - t0))
        if verbose:
            print(f"  lin. lloyd {k:3d}  E = {v['G']:.8f}  moved {ok.sum()}/{M}  "
                  f"max move {move:.2e}")
        if move < tol:
            break
    G = clipped_voronoi(Y, box)["G"]
    hist.append((len(hist), G, 0.0, 0, time.perf_counter() - t0))
    return dict(X=X, Y=Y, J=J, nit=len(hist) - 1, history=np.array(hist))


# ---------------------------------------------------------------------------
class _ModelObjective:
    """d -> G(Y + J d) and its gradient J^T grad_y G (Voronoi only)."""

    def __init__(self, Y, J, box):
        self.Y, self.J, self.box = Y, J, box
        self.M, self.n = J.shape[0], J.shape[2]
        self.cache = {}

    def __call__(self, dflat):
        d = dflat.reshape(self.M, self.n)
        Ym = self.Y + np.einsum("mkn,mn->mk", self.J, d)
        if not np.all(_inside(Ym, self.box)):
            return np.inf, np.zeros_like(dflat)
        v = clipped_voronoi(Ym, self.box, cache=self.cache)
        return v["G"], np.einsum("mkn,mk->mn", self.J, v["grad"]).ravel()


def cvt_trust_region(problem, X0, box=None, maxiter=50, inner_iters=100,
                     delta0=0.1, ftol=1e-9, patience=3, model_tol=0.5, reject_patience=10,
                     m=15, verbose=0, Y=None, J=None):
    """Variational CVT (Algorithm 2) with a linear model of F and trust radii.

    Outer iteration (one batch of evaluations):
      1. inner problem: minimize G(y + J d) over d with lb <= x + d <= ub and
         |d_i|_inf <= Delta_i (active-set L-BFGS, Voronoi only);
      2. evaluate F, DF at x + d (one batch);
      3. per sample: model error ratio e_i / |J_i d_i| with
         e_i = |F(x_i + d_i) - y_i - J_i d_i|;
      4. the moved subset is chosen with the true images and the Voronoi
         energy only: for tau = model_tol, model_tol/2, ..., the samples with
         ratio <= tau are moved, and the subset with the lowest energy is kept
         (if it decreases the energy; the linear model is typically too
         optimistic for samples on the boundary of the diagram, where F
         saturates); each subset is also tried together with the samples
         whose true displacement goes downhill (grad_y G . dy_i < 0);
      5. Delta_i is enlarged for accurate samples that used their full trust
         radius, reduced for samples that were not moved.
    Stops after maxiter outer iterations, when the relative energy decrease
    of accepted steps stays below ftol for `patience` iterations, after
    `reject_patience` consecutive rejected steps (radii reduced >= 2^10
    times), or when all radii vanish. (Rejected steps used to count towards
    `patience`: with parameters small compared with the box width, e.g.
    edge lengths ~1/N in [0, 1/2], three rejections at too large radii ended
    the stage.)
    """
    box = box if box is not None else problem.box
    X = np.array(X0, float, copy=True)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    width = float(np.max(ub - lb))
    if Y is None or J is None:
        Y, J = problem.F_and_jac(X)
    else:
        Y, J = Y.copy(), J.copy()
    G = clipped_voronoi(Y, box)["G"]
    delta = np.full(M, delta0 * width)
    dmin = 1e-10 * width
    hist = [(0, G, 0, 0.0, 0.0)]
    t0 = time.perf_counter()
    stall = reject = 0
    for k in range(1, maxiter + 1):
        lo = np.maximum(lb - X, -delta[:, None])
        hi = np.minimum(ub - X, delta[:, None])
        model = _ModelObjective(Y, J, box)
        lc = getattr(problem, "lincon", None)
        if lc is None:
            r = active_set_lbfgs(model, np.zeros(M * n), lo.ravel(), hi.ravel(),
                                 m=m, maxiter=inner_iters)
        else:                                 # A (x_i + d_i) <= b and the box/trust radius
            from .optim import active_set_lbfgs_lin
            Al, bl = np.asarray(lc[0], float), np.asarray(lc[1], float)
            Gl = np.vstack([Al, np.eye(n), -np.eye(n)])
            Hl = np.c_[np.maximum(bl - X @ Al.T, 0.0), hi, -lo]
            r = active_set_lbfgs_lin(model, np.zeros((M, n)), Gl, Hl, m=m, maxiter=inner_iters)
        d = r["x"].reshape(M, n)
        pred = G - r["f"]
        if not np.isfinite(pred) or pred <= 0:
            delta *= 0.5
            hist.append((k, G, 0, 0.0, time.perf_counter() - t0))
            if delta.max() < dmin:
                break
            continue
        Xn = np.clip(X + d, lb, ub)
        Yn, Jn = problem.F_and_jac(Xn)
        lin = np.einsum("mkn,mn->mk", J, d)
        err = np.linalg.norm(Yn - Y - lin, axis=1)
        size = np.linalg.norm(lin, axis=1)
        h = _spacing(Y)
        ratio = np.where(size > 1e-6 * h, err / np.maximum(size, 1e-300), 0.0)
        valid = _inside(Yn, box)
        # samples whose true displacement goes downhill for the energy
        gY = clipped_voronoi(Y, box)["grad"]
        downhill = valid & (np.sum(gY * (Yn - Y), axis=1) < 0)
        # choose the moved subset with the true images (Voronoi only): samples
        # whose model error is below tau, for decreasing tau, with or without
        # the downhill samples
        best_G, best_set = G, None
        for tau in model_tol * 0.5 ** np.arange(6):
            base = valid & (ratio <= tau)
            for sel in (base, base | downhill):
                if not sel.any():
                    continue
                Gs = clipped_voronoi(np.where(sel[:, None], Yn, Y), box)["G"]
                if Gs < best_G:
                    best_G, best_set = Gs, sel
        if best_set is not None:
            good = best_set
            X[good], Y[good], J[good] = Xn[good], Yn[good], Jn[good]
            used = np.abs(d).max(1) >= 0.9 * delta
            grow = good & used & (ratio <= 0.25)
            delta = np.where(grow, np.minimum(2 * delta, width), delta)
            delta = np.where(good, delta,
                             np.where(ratio > model_tol, 0.25, 0.5) * delta)
            rel = (G - best_G) / max(abs(G), 1e-300)
            G = best_G
            stall = stall + 1 if rel < ftol else 0
            reject = 0
            nacc = int(good.sum())
        else:
            # rejected step: only the radii shrink (a rejection says the radius
            # is too large for the linear model, not that the energy is stationary)
            delta = np.where(ratio > model_tol, 0.25, 0.5) * delta
            nacc = 0
            reject += 1
        hist.append((k, G, nacc, float(pred), time.perf_counter() - t0))
        if verbose:
            print(f"  TR {k:3d}  E = {G:.8f}  accepted {nacc}/{M}  "
                  f"pred {pred:.2e}  median Delta {np.median(delta):.2e}")
        if stall >= patience or reject >= reject_patience or delta.max() < dmin:
            break
    return dict(X=X, Y=Y, J=J, f=G, nit=len(hist) - 1, history=np.array(hist),
                message="trust region", time=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
def recenter_batched(problem, X, rounds=3, restore=3, threshold=0.9, delta=0.25,
                     tol=None, Y=None, J=None):
    """Re-centering (4.1), max-norm version, for all samples at once.

    Only samples with max_j |z_j| > threshold (z = scaled position in the box)
    are treated. `rounds` SQP rounds: per sample, the LP
        min t  s.t. -t <= z(x + d) <= t,  J d = y0 - F(x),  |d|_inf <= delta,
                    lb <= x + d <= ub
    on the linear model (no evaluation), then one batch at the new points;
    then `restore` Gauss-Newton rounds back onto F(x) = y0 (one batch each,
    quadratic convergence). A sample is replaced only if, at the end,
    |F(x) - y0| <= tol and its max-norm decreased. Batches: rounds + restore
    (+ 1 if Y, J are not given).
    """
    X = np.asarray(X, float)
    M, n = X.shape
    lb, ub = _bounds(problem, n)
    xc, hw = 0.5 * (lb + ub), 0.5 * (ub - lb)
    if Y is None or J is None:
        Y0, J0 = problem.F_and_jac(X)
    else:
        Y0, J0 = Y, J
    z0 = np.max(np.abs((X - xc) / hw), axis=1)
    idx = np.flatnonzero((z0 > threshold) & np.all(np.isfinite(Y0), axis=1))
    out = X.copy()
    moved = np.zeros(M, bool)
    if len(idx) == 0:
        return out, moved
    if tol is None:
        tol = 1e-8 * max(1.0, float(np.abs(Y0[idx]).max()))
    Xc, Yc, Jc = X[idx].copy(), Y0[idx].copy(), J0[idx].copy()
    Yt = Y0[idx]
    step = delta * np.max(ub - lb)
    Iz = np.diag(1.0 / hw)
    A_ub = np.r_[np.c_[Iz, -np.ones(n)], np.c_[-Iz, -np.ones(n)]]
    cobj = np.r_[np.zeros(n), 1.0]
    lincon = getattr(problem, "lincon", None)
    if lincon is not None:                    # A (x + d) <= b  ->  A d <= b - A x
        Al, bl = np.asarray(lincon[0], float), np.asarray(lincon[1], float)
        A_ub = np.r_[A_ub, np.c_[Al, np.zeros(len(bl))]]
    for _ in range(rounds):
        Xn = Xc.copy()
        for a in range(len(idx)):
            x = Xc[a]
            b_ub = np.r_[-(x - xc) / hw, (x - xc) / hw]
            if lincon is not None:
                b_ub = np.r_[b_ub, bl - Al @ x]
            bnds = [(max(lb[j] - x[j], -step), min(ub[j] - x[j], step))
                    for j in range(n)] + [(0.0, None)]
            lp = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=np.c_[Jc[a], np.zeros(2)],
                         b_eq=Yt[a] - Yc[a], bounds=bnds, method="highs")
            if lp.status == 0:
                Xn[a] = np.clip(x + lp.x[:n], lb, ub)
        Yn, Jn = problem.F_and_jac(Xn)
        ok = np.all(np.isfinite(Yn), axis=1)
        Xc[ok], Yc[ok], Jc[ok] = Xn[ok], Yn[ok], Jn[ok]
        step *= 0.5
    for _ in range(restore):
        d = gauss_newton_step(Jc, Yt - Yc, lb - Xc, ub - Xc, lin=_lin(problem, Xc))
        Xn = np.clip(Xc + d, lb, ub)
        Yn, Jn = problem.F_and_jac(Xn)
        ok = np.all(np.isfinite(Yn), axis=1) & (
            np.linalg.norm(Yn - Yt, axis=1) < np.linalg.norm(Yc - Yt, axis=1))
        Xc[ok], Yc[ok], Jc[ok] = Xn[ok], Yn[ok], Jn[ok]
    zc = np.max(np.abs((Xc - xc) / hw), axis=1)
    good = (np.linalg.norm(Yc - Yt, axis=1) <= tol) & (zc < z0[idx] - 1e-12)
    out[idx[good]] = Xc[good]
    moved[idx[good]] = True
    return out, moved

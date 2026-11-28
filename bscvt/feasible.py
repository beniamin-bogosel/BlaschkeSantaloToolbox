"""Feasible parameter sets: a box  lb <= x <= ub  and, optionally, linear
inequalities  A x <= b  (the same for every sample), declared by a problem as
`problem.lincon = (A, b)`.

With lincon = None every helper reduces exactly to the box operations used
before (np.clip, uniform sampling), so problems without linear constraints
behave bitwise as before.

  Feasible(problem)            the set, with
    .contains(X)                 feasibility of the rows of X
    .max_step(X, D)              largest t in [0, 1] with X + t D feasible (rows)
    .project(Y, X=None)          Euclidean projection of the rows of Y
                                 (X: feasible starting points, else the centre)
    .sample(M, rng)              random feasible samples (hit-and-run)
    .center                      Chebyshev centre (LP), a strictly feasible point
  qp(H, g, G, h, x0, W0=None)  convex QP  min 1/2 x'Hx + g'x  s.t.  G x <= h
                                 by a primal active-set method from a feasible x0
"""
import numpy as np
from scipy.optimize import linprog


def qp(H, g, G, h, x0, W0=(), maxiter=None, tol=1e-12):
    """min 1/2 x'Hx + g'x  s.t.  G x <= h,  H symmetric positive definite,
    x0 feasible. Primal active-set method (Nocedal & Wright, Alg. 16.3); the
    working set stays linearly independent; Bland's rule (smallest index)
    after a zero step prevents cycling at degenerate vertices.
    Returns (x, W, multipliers of W, iterations)."""
    x = np.array(x0, float)
    n = len(x)
    m = len(h)
    scale = np.maximum(np.linalg.norm(G, axis=1), 1e-300)
    W = []
    for j in W0:                                   # warm start: independent active rows
        if abs(G[j] @ x - h[j]) <= 1e-10 * scale[j] * max(1.0, abs(h[j])):
            cand = G[W + [j]]
            if np.linalg.matrix_rank(cand, tol=1e-10 * np.abs(cand).max()) == len(W) + 1:
                W.append(j)
    maxiter = maxiter or 10 * (n + m) + 50
    degenerate = False
    lam = np.zeros(0)
    for it in range(maxiter):
        gx = H @ x + g
        k = len(W)
        if k:
            GW = G[W]
            K = np.block([[H, GW.T], [GW, np.zeros((k, k))]])
            rhs = np.r_[-gx, np.zeros(k)]
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:          # (numerically) singular: least squares
                sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            p, lam = sol[:n], sol[n:]          # H p + gx + G_W' lam = 0
            Qw = np.linalg.qr(GW.T)[0]
            p = p - Qw @ (Qw.T @ p)            # G_W p = 0 exactly (ill-conditioned H)
        else:
            try:
                p = np.linalg.solve(H, -gx)
            except np.linalg.LinAlgError:
                p = np.linalg.lstsq(H, -gx, rcond=None)[0]
            lam = np.zeros(0)
        # p ~ 0: absolutely, or its predicted decrease is round-off relative
        # to the size of the objective (ill-conditioned H: p is noise)
        Hx = H @ x
        dec = -(gx @ p + 0.5 * p @ (H @ p))
        fscale = 0.5 * abs(x @ Hx) + abs(g @ x) + 1e-300
        if np.linalg.norm(p) <= tol * max(1.0, np.linalg.norm(x)) or dec <= 1e-13 * fscale:
            if k == 0 or lam.min() >= -tol * max(1.0, np.abs(lam).max()):
                return x, W, lam, it
            neg = np.flatnonzero(lam < 0)
            r = neg[np.argmin([W[i] for i in neg])] if degenerate else int(np.argmin(lam))
            W.pop(int(r))
            continue
        Gp = G @ p
        slack = h - G @ x
        inW = np.zeros(m, bool)
        inW[W] = True
        blk = (~inW) & (Gp > tol * scale * np.linalg.norm(p))
        if k and blk.any():                    # rows in span(G_W') are constant along
            Gb = G[blk]                        # the face (rate = round-off): not blocking
            dep = np.linalg.norm(Gb - (Gb @ Qw) @ Qw.T, axis=1) <= 1e-10 * scale[blk]
            blk[np.flatnonzero(blk)[dep]] = False
        alpha, j = 1.0, -1
        if blk.any():
            ratios = np.where(blk, np.maximum(slack, 0.0) / np.where(blk, Gp, 1.0), np.inf)
            rmin = ratios.min()
            if rmin < 1.0:
                cands = np.flatnonzero(ratios <= rmin * (1 + 1e-12) + 1e-300)
                j = int(cands.min()) if degenerate else int(cands[np.argmin(ratios[cands])])
                alpha = max(rmin, 0.0)
        x = x + alpha * p
        degenerate = alpha <= 1e-14
        if j >= 0:
            W.append(j)
    return x, W, lam, maxiter


class Feasible:
    """The feasible set of a problem (box, optionally A x <= b)."""

    def __init__(self, problem):
        self.lb, self.ub = problem.bounds()
        self.n = len(self.lb)
        lc = getattr(problem, "lincon", None)
        if lc is None:
            self.A = self.b = None
        else:
            self.A = np.atleast_2d(np.asarray(lc[0], float))
            self.b = np.asarray(lc[1], float).ravel()
            if self.A.shape != (len(self.b), self.n):
                raise ValueError(f"lincon: A must be (q, {self.n}), b (q,)")
        self._center = None

    @property
    def has_lin(self):
        return self.A is not None

    # -- all constraints as G x <= h (box rows included) --------------------
    def _Gh(self):
        I = np.eye(self.n)
        G = np.vstack([self.A, I, -I])
        h = np.r_[self.b, self.ub, -self.lb]
        return G, h

    def contains(self, X, tol=1e-10):
        X = np.atleast_2d(X)
        ok = np.all((X >= self.lb - tol) & (X <= self.ub + tol), axis=1)
        if self.has_lin:
            s = np.maximum(1.0, np.abs(self.b))
            ok &= np.all(X @ self.A.T - self.b <= tol * s, axis=1)
        return ok

    def max_step(self, X, D):
        """Largest t in [0, 1] (per row) with X + t D feasible (X feasible)."""
        X, D = np.atleast_2d(X), np.atleast_2d(D)
        with np.errstate(divide="ignore", invalid="ignore"):
            tu = np.where(D > 0, (self.ub - X) / D, np.inf)
            tl = np.where(D < 0, (self.lb - X) / D, np.inf)
            t = np.minimum(tu.min(1), tl.min(1))
            if self.has_lin:
                rate = D @ self.A.T
                slack = self.b - X @ self.A.T
                ta = np.where(rate > 0, np.maximum(slack, 0.0) / rate, np.inf)
                t = np.minimum(t, ta.min(1))
        return np.clip(t, 0.0, 1.0)

    @property
    def center(self):
        """Chebyshev centre of the feasible set (LP)."""
        if self._center is None:
            G, h = self._Gh() if self.has_lin else (np.vstack([np.eye(self.n), -np.eye(self.n)]),
                                                      np.r_[self.ub, -self.lb])
            nrm = np.linalg.norm(G, axis=1)
            res = linprog(np.r_[np.zeros(self.n), -1.0], A_ub=np.c_[G, nrm], b_ub=h,
                          bounds=[(None, None)] * self.n + [(0, None)], method="highs")
            if res.status != 0 or res.x[-1] <= 0:
                raise ValueError("feasible set has empty interior")
            self._center = res.x[:self.n]
        return self._center

    def project(self, Y, X=None):
        """Euclidean projection of the rows of Y onto the feasible set. X:
        feasible starting points for the active-set method (default: the
        centre). Without linear constraints: np.clip."""
        Y = np.asarray(Y, float)
        if not self.has_lin:
            return np.clip(Y, self.lb, self.ub)
        Y2 = np.atleast_2d(Y)
        out = Y2.copy()
        inside = self.contains(Y2, tol=0.0)
        G, h = self._Gh()
        I = np.eye(self.n)
        for i in np.flatnonzero(~inside):
            x0 = self.center if X is None else np.atleast_2d(X)[i]
            out[i] = qp(I, -Y2[i], G, h, x0)[0]
        return out.reshape(Y.shape)

    def sample(self, M, rng=None, steps=None):
        """Random feasible samples: uniform in the box without linear
        constraints, else hit-and-run chains (one per sample) started at the
        centre, `steps` moves each (default 10 n)."""
        rng = np.random.default_rng(rng)
        if not self.has_lin:
            return self.lb + (self.ub - self.lb) * rng.random((M, self.n))
        steps = steps or 10 * self.n
        X = np.tile(self.center, (M, 1))
        for _ in range(steps):
            U = rng.standard_normal((M, self.n))
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            tp = self._line_extent(X, U)
            tm = self._line_extent(X, -U)
            t = -tm + (tp + tm) * rng.random(M)
            X = X + t[:, None] * U
        return X

    def _line_extent(self, X, U):
        with np.errstate(divide="ignore", invalid="ignore"):
            tu = np.where(U > 0, (self.ub - X) / U, np.inf)
            tl = np.where(U < 0, (self.lb - X) / U, np.inf)
            t = np.minimum(tu.min(1), tl.min(1))
            rate = U @ self.A.T
            slack = self.b - X @ self.A.T
            t = np.minimum(t, np.where(rate > 0, np.maximum(slack, 0.0) / rate, np.inf).min(1))
        return np.maximum(t, 0.0)

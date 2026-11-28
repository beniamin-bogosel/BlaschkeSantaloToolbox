"""Bound-constrained minimization  min f(x)  s.t.  lb <= x <= ub.

active_set_lbfgs: projected two-metric quasi-Newton method (Bertsekas 1982,
Kim-Sra-Dhillon 2010) with an L-BFGS inverse Hessian on the free variables.

At each iterate x with gradient g:
  * eps-binding set  B = {i : x_i <= lb_i+eps and g_i > 0} U {x_i >= ub_i-eps and g_i < 0}
    with eps = min(eps0, ||x - P(x - g)||).  These variables get a scaled
    steepest-descent step (which pushes them onto their bound).
  * free set F = complement of B: d_F = -H_F g_F, where H_F is the L-BFGS
    two-loop recursion run with the stored pairs (s_F, y_F) restricted to F.
  * projected backtracking (Armijo) search along t -> P(x + t d).
  * memory update with (s, y) if the curvature s'y is sufficiently positive.
"""
import time
from collections import deque
import numpy as np


def _two_loop(q, pairs, F):
    """Apply restricted L-BFGS inverse Hessian to q (already restricted to F)."""
    alphas = []
    used = []
    for s, y in reversed(pairs):
        sF, yF = s[F], y[F]
        sy = sF @ yF
        if sy <= 1e-12 * np.linalg.norm(sF) * np.linalg.norm(yF) or sy <= 0:
            continue
        rho = 1.0 / sy
        a = rho * (sF @ q)
        q = q - a * yF
        alphas.append(a)
        used.append((sF, yF, rho))
    if not used:
        return None, None
    sF, yF, _ = used[0]               # most recent valid pair
    gamma = (sF @ yF) / (yF @ yF)
    r = q * gamma
    for (sF, yF, rho), a in zip(reversed(used), reversed(alphas)):
        b = rho * (yF @ r)
        r = r + (a - b) * sF
    return r, gamma


def active_set_lbfgs(fun, x0, lb, ub, m=15, maxiter=1000, maxfev=None,
                     gtol=1e-10, ftol=0.0, eps0=1e-3, c1=1e-4,
                     stall_tol=1e-14, stall_iters=20,
                     callback=None, verbose=0, print_every=50):
    """fun(x) -> (f, g). Returns dict(x, f, g, nit, nfev, history, message)."""
    lb = np.broadcast_to(np.asarray(lb, float), x0.shape)
    ub = np.broadcast_to(np.asarray(ub, float), x0.shape)
    proj = lambda z: np.minimum(np.maximum(z, lb), ub)

    t0 = time.perf_counter()
    x = proj(np.asarray(x0, float).copy())
    f, g = fun(x)
    nfev = 1
    pairs = deque(maxlen=m)
    hist = []
    message = "maximum number of iterations reached"
    gamma_prev = None
    nstall = 0

    for k in range(maxiter):
        pg = x - proj(x - g)
        pgn = np.linalg.norm(pg, np.inf)
        hist.append((k, f, pgn, nfev, time.perf_counter() - t0))
        if callback is not None:
            callback(k, x, f, g)
        if verbose and k % print_every == 0:
            print(f"  it {k:5d}  f = {f:.10f}  |pg|_inf = {pgn:.3e}  nfev = {nfev}")
        if pgn <= gtol:
            message = "projected gradient below gtol"
            break
        if maxfev is not None and nfev >= maxfev:
            message = "maximum number of function evaluations reached"
            break

        eps = min(eps0, np.linalg.norm(pg))
        B = ((x <= lb + eps) & (g > 0)) | ((x >= ub - eps) & (g < 0))
        F = ~B

        d = np.zeros_like(x)
        rF, gamma = _two_loop(g[F].copy(), pairs, F)
        if rF is None:                # no usable curvature pairs on F
            gamma = gamma_prev if gamma_prev is not None else \
                1.0 / max(np.linalg.norm(g, np.inf), 1e-12)
            rF = gamma * g[F]
        else:
            gamma_prev = gamma
        d[F] = -rF
        d[B] = -gamma * g[B]

        # projected Armijo backtracking
        t = 1.0
        accepted = False
        for _ in range(40):
            xt = proj(x + t * d)
            step = xt - x
            dec = g @ step
            if dec >= 0:              # not a descent step: shrink
                t *= 0.5
                continue
            ft, gt = fun(xt)
            nfev += 1
            if ft <= f + c1 * dec:
                accepted = True
                break
            # safeguarded quadratic interpolation (phi(0)=f, slope ~ dec/t)
            denom = 2.0 * (ft - f - dec)
            tq = -dec * t / denom if denom > 0 else 0.5 * t
            t = min(max(tq, 0.1 * t), 0.5 * t)

        if not accepted:
            if pairs:                 # reset memory and retry with steepest descent
                pairs.clear()
                gamma_prev = None
                continue
            message = "line search failed"
            break

        s, y = xt - x, gt - g
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            pairs.append((s, y))
        df = f - ft
        x, f, g = xt, ft, gt
        if ftol > 0 and df <= ftol * max(1.0, abs(f)):
            message = "relative decrease below ftol"
            break
        nstall = nstall + 1 if df <= stall_tol * max(1.0, abs(f)) else 0
        if nstall >= stall_iters:
            message = "stalled (no decrease at machine precision)"
            break

    pg = x - proj(x - g)
    hist.append((len(hist), f, np.linalg.norm(pg, np.inf), nfev,
                 time.perf_counter() - t0))
    return dict(x=x, f=f, g=g, nit=len(hist) - 1, nfev=nfev,
                history=np.array(hist), message=message,
                time=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Block-separable linear inequality constraints
# ---------------------------------------------------------------------------

def _two_loop_full(q, pairs):
    """L-BFGS inverse Hessian (full space) applied to q; None without pairs."""
    alphas, used = [], []
    for s, y in reversed(pairs):
        sy = s @ y
        if sy <= 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            continue
        a = (s @ q) / sy
        q = q - a * y
        alphas.append(a)
        used.append((s, y, sy))
    if not used:
        return None, None
    s, y, sy = used[0]
    gamma = sy / (y @ y)
    r = gamma * q
    for (s, y, sy), a in zip(reversed(used), reversed(alphas)):
        r = r + s * (a - (y @ r) / sy)
    return r, gamma


class _Block:
    """Working set of one block: active constraint indices, orthonormal basis
    Q of span(G_W^T) and R (G_W^T = Q R)."""
    __slots__ = ("W", "Q", "R")

    def __init__(self):
        self.W, self.Q, self.R = [], None, None

    def set(self, W, G):
        self.W = list(W)
        if self.W:
            self.Q, self.R = np.linalg.qr(G[self.W].T)
        else:
            self.Q = self.R = None

    def project(self, v):
        if self.Q is None:
            return v
        if len(self.W) == len(v):                      # vertex: no feasible direction
            return np.zeros_like(v)
        w = v - self.Q @ (self.Q.T @ v)
        return w - self.Q @ (self.Q.T @ w)             # twice: round-off relative to |w|, not |v|

    def add(self, j, G):
        """Add constraint j unless G_j is (numerically) in span(G_W^T): such a
        row is constant along the face, so it cannot block it."""
        gj = G[j]
        if self.Q is not None and \
                np.linalg.norm(gj - self.Q @ (self.Q.T @ gj)) <= 1e-10 * np.linalg.norm(gj):
            return False
        self.set(self.W + [int(j)], G)
        return True

    def multipliers(self, g):
        """lambda with g + G_W^T lambda = 0 (least squares)."""
        try:
            return -np.linalg.solve(self.R, self.Q.T @ g)
        except np.linalg.LinAlgError:
            return -np.linalg.lstsq(self.R, self.Q.T @ g, rcond=None)[0]


def active_set_lbfgs_lin(fun, X0, G, Hrhs, m=15, maxiter=1000, maxfev=None, gtol=1e-10,
                         ftol=0.0, c1=1e-4, stall_tol=1e-14, stall_iters=20,
                         callback=None, verbose=0, print_every=50):
    """min f(X) over X (M, n) subject to  G X_i <= Hrhs_i  for every block
    (row) i: G (q, n) common, Hrhs (q,) or (M, q). X0 must be feasible.
    fun(x) -> (f, g) with x = X.ravel().

    Active-set method with an L-BFGS metric:
      * per block a linearly independent working set W_i of active
        constraints; P_i = projection onto their null space;
      * direction d = -P H P g (H: L-BFGS inverse Hessian on the full space),
        a descent direction whenever P g != 0;
      * search along the piecewise linear path X_i + min(t, t_i) d_i, t_i the
        largest feasible step of block i (blocks stop at the first constraint
        they hit, which then enters W_i), Armijo backtracking on t;
      * a block releases the constraint with the most negative multiplier
        when -lambda_min exceeds the norm of its projected gradient.
    Stops when every block is stationary with non-negative multipliers.
    Returns dict(x, f, g, nit, nfev, history, message, time, active).
    """
    X = np.array(X0, float)
    M, n = X.shape
    q = G.shape[0]
    Hr = np.broadcast_to(np.asarray(Hrhs, float), (M, q))
    gscale = np.maximum(np.linalg.norm(G, axis=1), 1e-300)
    t0 = time.perf_counter()
    f, g = fun(X.ravel())
    g = g.reshape(M, n)
    nfev = 1
    blocks = [_Block() for _ in range(M)]
    tol_act = 1e-10 * np.maximum(1.0, np.abs(Hr))
    slack = Hr - X @ G.T
    for i in range(M):                                  # initial working sets
        W = []
        for j in np.flatnonzero(slack[i] <= tol_act[i]):
            cand = G[W + [j]]
            if np.linalg.matrix_rank(cand, tol=1e-10 * np.abs(cand).max()) == len(W) + 1:
                W.append(int(j))
            if len(W) == n:
                break
        blocks[i].set(W, G)
    pairs = deque(maxlen=m)
    hist = []
    message = "maximum number of iterations reached"
    nstall = 0
    gamma_prev = None

    def projected(V):
        return np.array([b.project(v) for b, v in zip(blocks, V)])

    for k in range(maxiter):
        Pg = projected(g)
        pgn = np.abs(Pg).max()
        hist.append((k, f, pgn, nfev, time.perf_counter() - t0))
        if callback is not None:
            callback(k, X.ravel(), f, g.ravel())
        if verbose and k % print_every == 0:
            print(f"  it {k:5d}  f = {f:.10f}  |Pg|_inf = {pgn:.3e}  nfev = {nfev}")
        # release constraints of stationary blocks with negative multipliers
        bn = np.abs(Pg).max(1)
        released = False
        for i in range(M):
            b = blocks[i]
            if b.W:
                # release when the most negative multiplier dominates the
                # projected gradient of the block (moving off that constraint
                # then decreases f faster than moving on the face)
                lam = b.multipliers(g[i])
                lam_tol = 1e-12 * max(1.0, np.abs(g[i]).max())
                if lam.min() < -max(lam_tol, bn[i]):
                    W = list(b.W)
                    W.pop(int(np.argmin(lam)))
                    b.set(W, G)
                    released = True
        if released:
            Pg = projected(g)
            pgn = np.abs(Pg).max()
        elif pgn <= gtol:
            message = "KKT point (projected gradient below gtol)"
            break
        if maxfev is not None and nfev >= maxfev:
            message = "maximum number of function evaluations reached"
            break
        r, gamma = _two_loop_full(Pg.ravel(), pairs)
        if r is None:
            gamma = gamma_prev if gamma_prev is not None else 1.0 / max(pgn, 1e-12)
            r = gamma * Pg.ravel()
        else:
            gamma_prev = gamma
        D = -projected(r.reshape(M, n))
        dec0 = np.sum(g * D)
        if not dec0 < 0:                                # safeguard: steepest descent on the faces
            D = -gamma * Pg
            dec0 = np.sum(g * D)
            if not dec0 < 0:
                message = "no descent direction"
                break
        # per-block maximal steps and blocking constraints
        rate = D @ G.T                                  # (M, q)
        slack = np.maximum(Hr - X @ G.T, 0.0)
        inW = np.zeros((M, q), bool)
        for i, b in enumerate(blocks):
            inW[i, b.W] = True
        blk = (~inW) & (rate > 1e-12 * gscale * np.linalg.norm(D, axis=1, keepdims=True))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(blk, slack / np.where(blk, rate, 1.0), np.inf)
        tmax = ratios.min(1)
        jblk = ratios.argmin(1)
        t = 1.0
        accepted = False
        for _ in range(40):
            tt = np.minimum(t, tmax)
            Xt = X + tt[:, None] * D
            dec = np.sum(g * (Xt - X))
            if dec >= 0:
                t *= 0.5
                continue
            ft, gt = fun(Xt.ravel())
            nfev += 1
            if ft <= f + c1 * dec:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            if pairs:
                pairs.clear()
                gamma_prev = None
                continue
            message = "line search failed"
            break
        gt = gt.reshape(M, n)
        for i in np.flatnonzero(tt >= tmax - 1e-15):    # blocks that reached a constraint
            if np.isfinite(tmax[i]):
                b = blocks[i]
                if len(b.W) < n:
                    b.add(int(jblk[i]), G)
        s, y = (Xt - X).ravel(), (gt - g).ravel()
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            pairs.append((s, y))
        df = f - ft
        X, f, g = Xt, ft, gt
        if ftol > 0 and df <= ftol * max(1.0, abs(f)):
            message = "relative decrease below ftol"
            break
        nstall = nstall + 1 if df <= stall_tol * max(1.0, abs(f)) else 0
        if nstall >= stall_iters:
            message = "stalled (no decrease at machine precision)"
            break
    Pg = projected(g)
    hist.append((len(hist), f, np.abs(Pg).max(), nfev, time.perf_counter() - t0))
    return dict(x=X.ravel(), f=f, g=g.ravel(), nit=len(hist) - 1, nfev=nfev,
                history=np.array(hist), message=message, time=time.perf_counter() - t0,
                active=[list(b.W) for b in blocks])

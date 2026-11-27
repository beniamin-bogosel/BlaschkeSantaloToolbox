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


def active_set_lbfgs_wolfe(fun, x0, lb, ub, m=15, maxiter=1000, maxfev=None,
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

        # weak Wolfe line search along the projected path (Lewis-Overton:
        # bracketing by doubling / bisection, suited to non-smooth f)
        c2 = 0.9
        t, lo_t, hi_t = 1.0, 0.0, np.inf
        accepted = False
        for _ in range(40):
            xt = proj(x + t * d)
            step = xt - x
            dec = g @ step
            if dec >= 0:
                hi_t = t
                t = 0.5 * (lo_t + hi_t)
                continue
            ft, gt = fun(xt)
            nfev += 1
            if not np.isfinite(ft) or ft > f + c1 * dec:      # Armijo fails
                hi_t = t
            elif gt @ step < c2 * dec:                         # curvature fails
                lo_t = t
                accepted_cand = (xt, ft, gt)
            else:
                accepted = True
                break
            t = 2 * lo_t if hi_t == np.inf else 0.5 * (lo_t + hi_t)
        if not accepted and lo_t > 0:          # Armijo point without curvature
            xt, ft, gt = accepted_cand
            accepted = True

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

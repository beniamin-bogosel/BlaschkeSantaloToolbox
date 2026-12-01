"""User code for the tutorial (independent of bscvt): general convex polygons
with bound constraints only, as the region between a concave roof and a
convex floor (the construction of Section 5 of Bogosel-Buttazzo-Oudet,
without symmetry assumptions).

After a similarity, a convex set has x-extent [0, 1] and is
    {(x, y): 0 <= x <= 1, g(x) <= y <= f(x)},  f concave, g convex.
On the grid x_j = (1 - cos(pi j/N))/2, j = 0..N (clustered at both ends, where
the boundary turns vertical), with the tents
    psi_l(x) = min(x / (4 x_l), (1 - x) / (4 (1 - x_l)))   (concave, 0 at x = 0, 1)
the parameters z = (e0, e1, gamma, k_1..k_{N-1}, kappa_1..kappa_{N-1}) give
    f(x) = e0 (1 - x) + (e1 + gamma) x + sum_l k_l psi_l(x),
    g(x) = gamma x - sum_l kappa_l psi_l(x).
f is concave and g convex when k, kappa >= 0, and f - g is concave with
f - g = e0 at x = 0 and e1 at x = 1, so e0, e1 >= 0 give f >= g: every point of
the box is a convex polygon (bounds only, no other constraint). e0, e1 are the
vertical sides at x = 0, 1, gamma the slope of the chord of g; k_l is the
slope jump of f at x_l times 4 x_l (1 - x_l) (about the turning angle for
round shapes, at most 4 * height at a corner).

The polygon: lower chain (x_j, g_j), j = 0..N, then upper chain (x_j, f_j),
j = N..0; its vertices are linear in z (x fixed). F = (4 pi A/P^2,
A^2/(2 pi W)) as in polygons.py; the graph edges have horizontal length > 0
and the vertical sides contribute e0 + e1, so P is smooth on the box.

    F_and_jac(Z) -> Y (M, 2), J (M, 2, n)    vectorized, n = 2N + 1
    from_polygon(P, N) -> z                  a convex polygon, rotated along its diameter
"""
import numpy as np

from polygons import moments

BOUNDS = dict(e=(0.0, 1.0), gamma=(-1.0, 1.0), k=(0.0, 4.0))


def grid(N):
    return (1 - np.cos(np.pi * np.arange(N + 1) / N)) / 2


def tents(x):
    xl = x[1:-1]
    return np.minimum(x[:, None] / (4 * xl), (1 - x[:, None]) / (4 * (1 - xl)))


def chains(N):
    """x (N+1,), Bf, Bg (N+1, n): f = Bf z, g = Bg z at the grid points."""
    x = grid(N)
    T = tents(x)
    n = 2 * N + 1
    Bf, Bg = np.zeros((N + 1, n)), np.zeros((N + 1, n))
    Bf[:, 0], Bf[:, 1], Bf[:, 2] = 1 - x, x, x
    Bf[:, 3:N + 2] = T
    Bg[:, 2] = x
    Bg[:, N + 2:] = -T
    return x, Bf, Bg


def bounds(N):
    lb = np.r_[0.0, 0.0, BOUNDS["gamma"][0], np.zeros(2 * (N - 1))]
    ub = np.r_[BOUNDS["e"][1], BOUNDS["e"][1], BOUNDS["gamma"][1],
               np.full(2 * (N - 1), BOUNDS["k"][1])]
    return lb, ub


def vertices(z):
    """Vertices (2N+2, 2), counter-clockwise, of one polygon."""
    z = np.asarray(z, float)
    N = (len(z) - 1) // 2
    x, Bf, Bg = chains(N)
    return np.c_[np.r_[x, x[::-1]], np.r_[Bg @ z, (Bf @ z)[::-1]]]


def F_and_jac(Z):
    """(4 pi A/P^2, A^2/(2 pi W)) (M, 2) and the Jacobian (M, 2, n);
    degenerate polygons (area < 1e-8 diam^2) give NaN."""
    Z = np.atleast_2d(np.asarray(Z, float))
    M, n = Z.shape
    N = (n - 1) // 2
    x, Bf, Bg = chains(N)
    By = np.vstack([Bg, Bf[::-1]])                          # y of the vertices = By z
    V = np.stack([np.broadcast_to(np.r_[x, x[::-1]], (M, 2 * N + 2)), Z @ By.T], -1)
    A, gA, S, gS, W0, gW0 = moments(V)
    dx = np.diff(x)
    P = Z[:, 0] + Z[:, 1]                                   # vertical sides
    dP = np.zeros((M, n))
    dP[:, :2] = 1.0
    for B in (Bf, Bg):                                      # graph edges
        DB = np.diff(B, axis=0)                             # (N, n)
        dy = Z @ DB.T
        L = np.sqrt(dx**2 + dy**2)
        P = P + L.sum(1)
        dP += (dy / L) @ DB
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = ~(A > 1e-8 * np.maximum(1.0, np.ptp(V[..., 1], axis=1)) ** 2)
        A = np.where(bad, np.nan, A)
        SS = np.einsum("mk,mk->m", S, S)
        W = W0 - SS / A
        gW = gW0 - (2 * np.einsum("mk,mkjd->mjd", S, gS) * A[:, None, None]
                    - SS[:, None, None] * gA) / A[:, None, None] ** 2
        dA = gA[..., 1] @ By                                # only the y of the vertices move
        dW = gW[..., 1] @ By
        Y = np.c_[4 * np.pi * A / P**2, A**2 / (2 * np.pi * W)]
        Jx = 4 * np.pi * (dA / P[:, None] ** 2 - 2 * (A / P**3)[:, None] * dP)
        Jy = (2 * (A * W)[:, None] * dA - (A**2)[:, None] * dW) / (2 * np.pi * W[:, None] ** 2)
    return Y, np.stack([Jx, Jy], 1)


def _envelope(P, xs):
    """Lower and upper y of the convex polygon P at the abscissae xs."""
    lo, hi = np.full(len(xs), np.inf), np.full(len(xs), -np.inf)
    Q = np.roll(P, -1, 0)
    for (x0, y0), (x1, y1) in zip(P, Q):
        a, b = min(x0, x1), max(x0, x1)
        m = (xs >= a - 1e-12) & (xs <= b + 1e-12)
        if not m.any():
            continue
        if b - a < 1e-14:                                   # vertical edge
            ys = np.c_[np.full(m.sum(), y0), np.full(m.sum(), y1)]
        else:
            t = np.clip((xs[m] - x0) / (x1 - x0), 0, 1)
            yy = y0 + t * (y1 - y0)
            ys = np.c_[yy, yy]
        lo[m] = np.minimum(lo[m], ys.min(1))
        hi[m] = np.maximum(hi[m], ys.max(1))
    return lo, hi


def from_polygon(P, N):
    """Parameters of the convex polygon P (k, 2), rotated so that its diameter
    is horizontal and scaled to x-extent [0, 1]; the roof and the floor are
    the piecewise linear interpolants of P's boundary at the grid points
    (exact for the grid's own polygons), clipped to the box."""
    P = np.asarray(P, float)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    d = (P[j] - P[i]) / D[i, j]
    R = np.array([[d[0], d[1]], [-d[1], d[0]]])
    Q = (P - P[i]) @ R.T / D[i, j]                          # diameter on [0, 1] x {0}
    x = grid(N)
    g, f = _envelope(Q, x)
    f, g = f - g[0], g - g[0]
    T = 4 * x[1:-1] * (1 - x[1:-1])
    sf, sg = np.diff(f) / np.diff(x), np.diff(g) / np.diff(x)
    z = np.r_[f[0] - g[0], f[-1] - g[-1], g[-1] - g[0],
              (sf[:-1] - sf[1:]) * T, (sg[1:] - sg[:-1]) * T]
    lb, ub = bounds(N)
    return np.clip(z, lb, ub)

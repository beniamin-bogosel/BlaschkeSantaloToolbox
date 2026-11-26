"""User code (independent of bscvt): the (A, D, r) diagram of planar convex sets.

Reference: A. Delyon, A. Henrot, Y. Privat, The missing (A, D, r) diagram,
Annales de l'Institut Fourier 72(5), 2022. arXiv:2005.05749.

For a planar convex body K with area A, diameter D and inradius r the
diagram is drawn in the scale-invariant coordinates
    x = 2 r / D,   y = pi r^2 / A        (both in [0, 1]; disk = (1, 1)).

Parametrization chosen here: K = convex hull of m points p_1..p_m in
[-1, 1]^2, parameters p = (p_1, ..., p_m) in [-1, 1]^(2m). Any parameter is
admissible and every convex polygon with at most m vertices is obtained.
  * A: shoelace formula on the hull;
  * D: largest distance between two hull vertices;
  * r: largest disk inside the hull, a linear program over the hull edges
    (center c, radius rho; n_k . c + rho <= b_k for each edge k).
Derivatives: A as usual; D through the maximizing pair; r by differentiating
the active constraints of the linear program (n_k . c + rho = n_k . v_k).
Points inside the hull have zero derivative. F is piecewise smooth (D and r
are maxima): the formulas hold away from ties.

This module only depends on numpy and scipy; the toolbox calls adr(p).
"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

ROT = np.array([[0.0, 1.0], [-1.0, 0.0]])        # n = ROT t  (outward for CCW)


def area_diameter_inradius(P):
    """A, D, r of conv(P) and their gradients w.r.t. the points P (m, 2)."""
    m = len(P)
    hull = ConvexHull(P)
    h = hull.vertices                            # counter-clockwise in 2D
    V = P[h]
    k = len(h)
    Vn, Vp = np.roll(V, -1, 0), np.roll(V, 1, 0)

    # area
    A = 0.5 * np.sum(V[:, 0] * Vn[:, 1] - Vn[:, 0] * V[:, 1])
    gA = 0.5 * np.c_[Vn[:, 1] - Vp[:, 1], Vp[:, 0] - Vn[:, 0]]

    # diameter
    Dm = np.linalg.norm(V[:, None] - V[None], axis=2)
    i, j = np.unravel_index(np.argmax(Dm), Dm.shape)
    D = Dm[i, j]
    gD = np.zeros((k, 2))
    gD[i] = (V[i] - V[j]) / D
    gD[j] = -gD[i]

    # inradius: max rho  s.t.  n_e . c + rho <= n_e . v_e  (edge e = v_e -> v_{e+1})
    T = Vn - V
    L = np.linalg.norm(T, axis=1)
    T = T / L[:, None]
    N = T @ ROT.T
    b = np.sum(N * V, axis=1)
    lp = linprog(c=[0, 0, -1], A_ub=np.c_[N, np.ones(k)], b_ub=b,
                 bounds=[(None, None), (None, None), (0, None)], method="highs")
    if lp.status != 0:
        raise RuntimeError("inradius LP failed: " + lp.message)
    cx, cy, r = lp.x
    c = np.array([cx, cy])
    slack = b - N @ c - r
    act = np.flatnonzero(slack <= 1e-9 * max(1.0, D))
    # d(rho): rows [n_e, 1] (dc, drho) = n_e . dv_e - dn_e . (c - v_e)
    Mrows = np.c_[N[act], np.ones(len(act))]
    Minv = np.linalg.pinv(Mrows)                 # least squares if degenerate
    wr = Minv[2]                                 # drho = wr . rhs
    gr = np.zeros((k, 2))
    for w, e in zip(wr, act):
        a, bnext = e, (e + 1) % k
        Pt = np.eye(2) - np.outer(T[e], T[e])
        g = Pt.T @ ROT.T @ (c - V[e]) / L[e]     # rhs = n.dv_a + g.(dv_a - dv_b)
        gr[a] += w * (N[e] + g)
        gr[bnext] += w * (-g)

    # back to all points (interior points: zero)
    G = np.zeros((3, m, 2))
    G[0, h], G[1, h], G[2, h] = gA, gD, gr
    return A, D, r, G


def adr(p):
    """The function handed to the toolbox: (x, y) = (2r/D, pi r^2/A) and its
    Jacobian (2, 2m) for the convex hull of the points p.reshape(m, 2).

    (x, y) is invariant under translations and dilations of the points, so the
    computations are done on the normalized points Q = (P - mean) / s (s = size
    of the point cloud): this keeps the tolerances of the hull and of the
    linear program meaningful for small shapes. By invariance, the Jacobian
    with respect to P is the one with respect to Q divided by s.
    """
    P = np.asarray(p, float).reshape(-1, 2)
    s = np.ptp(P, axis=0).max()
    if s <= 1e-12:
        raise ValueError("all points coincide")
    Q = (P - P.mean(0)) / s
    A, D, r, (gA, gD, gr) = area_diameter_inradius(Q)
    if A <= 1e-10:
        raise ValueError("degenerate (flat) convex hull")
    x = 2 * r / D
    y = np.pi * r ** 2 / A
    Jx = 2 * gr / D - 2 * r / D ** 2 * gD
    Jy = 2 * np.pi * r / A * gr - np.pi * r ** 2 / A ** 2 * gA
    return np.array([x, y]), np.vstack([Jx.ravel(), Jy.ravel()]) / s


# exact boundary of the diagram (Delyon, Henrot, Privat, Section 1.2)
def _area_slice(D):                              # |K_S(D)|, r = 1 (Definition 1)
    return np.sqrt(D ** 2 - 4) + D ** 2 / 2 * np.arcsin(2 / D)


def _area_nonagon(D):                            # |K_E(D)|, r = 1 (formula (3))
    t1 = np.arccos(np.sqrt(3) / D)
    return 1.5 * D ** 2 * (np.pi / 3 - t1) + 1.5 * np.sqrt(3) * (np.sqrt(D ** 2 - 3) - 1)


def _d_star():
    from scipy.optimize import brentq
    return brentq(lambda D: _area_slice(D) - _area_nonagon(D), 2.2, 2 * np.sqrt(3) - 1e-9)


D_STAR = _d_star()                               # ~ 2.3888 (Theorem 2)


def y_upper(x):
    """Upper curve: two-cap bodies (Theorem 1)."""
    x = np.asarray(x, float)
    return np.pi * x / (x * (np.pi - 2 * np.arccos(x)) + 2 * np.sqrt(1 - x ** 2))


def y_lower(x):
    """Lower curve: symmetric slices for x <= 2/D*, smoothed nonagons above (Theorem 2)."""
    x = np.asarray(x, float)
    slice_ = np.pi * x ** 2 / (2 * x * np.sqrt(1 - x ** 2) + 2 * np.arcsin(x))
    with np.errstate(invalid="ignore"):
        nonagon = np.pi * x ** 2 / (2 * np.pi - 6 * np.arccos(np.sqrt(3) * x / 2)
                                    + 3 * np.sqrt(3) * x / 2 * (np.sqrt(4 - 3 * x ** 2) - x))
    return np.where(x <= 2 / D_STAR, slice_, nonagon)

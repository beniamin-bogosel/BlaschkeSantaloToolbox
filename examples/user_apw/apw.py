"""User code (independent of bscvt): area, perimeter and moment of inertia of
planar convex polygons.

For a convex body K with area A, perimeter P and polar moment of inertia
about its centroid W = int_K |x - g|^2 dx, the scale-invariant coordinates
    x = 4 pi A / P^2          (isoperimetric ratio, x <= 1)
    y = A^2 / (2 pi W)        (y <= 1, by the Saint-Venant-type inequality)
both equal 1 for the disk. (Section 5 of Bogosel-Buttazzo-Oudet uses
(100 A/P^2, A^2/W) for sets with two axes of symmetry; see also
R. Gastaldello, A. Henrot, I. Lucardesi on the (A, P, W) diagram.)

Parametrization: K = convex hull of m points p_1..p_m in [-1, 1]^2,
parameters p in [-1, 1]^(2m) (any value admissible, every convex polygon with
at most m vertices obtained). A, P and W are smooth functions of the hull
vertices (shoelace-type formulas); points inside the hull have zero
derivative. (x, y) is invariant under translations and dilations; the
computation is done on normalized points (see adr.py for the argument).
"""
import numpy as np
from scipy.spatial import ConvexHull


def polygon_APW(V):
    """A, P, W (about the centroid) of the polygon V (k, 2) (counter-clockwise)
    and their gradients (k, 2) with respect to the vertices."""
    W1 = np.roll(V, -1, 0)                      # next vertex
    W0 = np.roll(V, 1, 0)                       # previous vertex
    x0, y0, x1, y1 = V[:, 0], V[:, 1], W1[:, 0], W1[:, 1]
    c = x0 * y1 - x1 * y0                       # edge cross products

    A = 0.5 * c.sum()
    gA = 0.5 * np.c_[W1[:, 1] - W0[:, 1], W0[:, 0] - W1[:, 0]]

    d = W1 - V
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    P = L.sum()
    gP = -u + np.roll(u, 1, 0)

    # first moments S = int x dx; derivatives w.r.t. the start (s) and end (e)
    # point of each edge, then gathered on the vertices
    Sx = ((x0 + x1) * c).sum() / 6
    Sy = ((y0 + y1) * c).sum() / 6
    dSx_s = np.c_[c + (x0 + x1) * y1, -(x0 + x1) * x1] / 6
    dSx_e = np.c_[c - (x0 + x1) * y0, (x0 + x1) * x0] / 6
    dSy_s = np.c_[(y0 + y1) * y1, c - (y0 + y1) * x1] / 6
    dSy_e = np.c_[-(y0 + y1) * y0, c + (y0 + y1) * x0] / 6
    gSx = dSx_s + np.roll(dSx_e, 1, 0)
    gSy = dSy_s + np.roll(dSy_e, 1, 0)

    # polar moment about the origin
    q = x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1
    Wo = (c * q).sum() / 12
    ds = np.c_[q * y1 + c * (2 * x0 + x1), -q * x1 + c * (2 * y0 + y1)]
    de = np.c_[-q * y0 + c * (x0 + 2 * x1), q * x0 + c * (y0 + 2 * y1)]
    gWo = (ds + np.roll(de, 1, 0)) / 12

    # about the centroid: W = Wo - |S|^2 / A
    W = Wo - (Sx ** 2 + Sy ** 2) / A
    gW = gWo - 2 * (Sx * gSx + Sy * gSy) / A + (Sx ** 2 + Sy ** 2) / A ** 2 * gA
    return A, P, W, gA, gP, gW


def apw(p):
    """The function handed to the toolbox: (x, y) = (4 pi A/P^2, A^2/(2 pi W))
    and its Jacobian (2, 2m) for the convex hull of the points p.reshape(m, 2)."""
    Pts = np.asarray(p, float).reshape(-1, 2)
    s = np.ptp(Pts, axis=0).max()
    if s <= 1e-12:
        raise ValueError("all points coincide")
    Q = (Pts - Pts.mean(0)) / s
    hull = ConvexHull(Q)
    h = hull.vertices                           # counter-clockwise
    A, P, W, gA, gP, gW = polygon_APW(Q[h])
    if A <= 1e-10:
        raise ValueError("degenerate (flat) convex hull")
    x = 4 * np.pi * A / P ** 2
    y = A ** 2 / (2 * np.pi * W)
    Jx = 4 * np.pi * (gA / P ** 2 - 2 * A * gP / P ** 3)
    Jy = (2 * A * W * gA - A ** 2 * gW) / (2 * np.pi * W ** 2)
    G = np.zeros((2, len(Pts), 2))
    G[0, h], G[1, h] = Jx, Jy
    return np.array([x, y]), G.reshape(2, -1) / s

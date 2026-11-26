"""Voronoi diagram restricted to a rectangle, with exact polygon integrals.

Clipping by reflection: for points y_i inside a box D, add the mirror image
y_i' of y_i across a side S of D. The bisector of y_i and y_i' is S itself, and
inside D a mirror image is never closer than its original, so the cells of the
original points in the enlarged diagram are exactly their cells clipped to D --
provided every point whose (unclipped) cell crosses S is mirrored across S.

clipped_voronoi does this with two Delaunay triangulations (Qhull):
  1. Delaunay of the points alone; from the circumcentres around each point
     find which cells cross which side (cells of convex-hull points are
     unbounded and are mirrored across every side);
  2. Delaunay of the points plus only the needed mirror images; each cell is
     the polygon of circumcentres of the triangles around its point.
clipped_voronoi_reference mirrors every point across every side and uses
scipy.spatial.Voronoi (simpler, ~10x slower; kept for testing).

For each cell V_i we return
    area_i     = |V_i|
    centroid_i = (1/|V_i|) int_{V_i} x dx
    energy_i   = int_{V_i} |x - y_i|^2 dx
and the CVT energy  G = sum_i energy_i  with gradient  dG/dy_i = 2|V_i|(y_i - c_i).
"""
import numpy as np
from scipy.spatial import Delaunay, QhullError, Voronoi


def _reflect(U, idx_by_side, box):
    x0, x1, y0, y1 = box
    out = []
    for k, idx in enumerate(idx_by_side):
        R = U[idx].copy()
        if k == 0:
            R[:, 0] = 2 * x0 - R[:, 0]
        elif k == 1:
            R[:, 0] = 2 * x1 - R[:, 0]
        elif k == 2:
            R[:, 1] = 2 * y0 - R[:, 1]
        else:
            R[:, 1] = 2 * y1 - R[:, 1]
        out.append(R)
    return np.vstack([U] + out)


def _circumcenters(T):
    """T: (m,3,2) triangles -> (m,2) circumcentres."""
    A = T[:, 0]
    b = T[:, 1] - A
    c = T[:, 2] - A
    d = 2.0 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    b2 = np.sum(b * b, 1)
    c2 = np.sum(c * c, 1)
    ux = (c[:, 1] * b2 - b[:, 1] * c2) / d
    uy = (b[:, 0] * c2 - c[:, 0] * b2) / d
    return A + np.c_[ux, uy]


def _incident(P, simplices, nkeep):
    """Circumcentres of the triangles incident to points 0..nkeep-1,
    as flattened (vertices, owner) arrays."""
    cc = _circumcenters(P[simplices])
    t = np.repeat(np.arange(len(simplices)), 3)
    v = simplices.ravel()
    m = v < nkeep
    return cc[t[m]], v[m]


def _integrate(U, Vabs, owner, Mu):
    """Integrals over the convex polygons given by unordered vertices Vabs
    with owner ids (every owner in 0..Mu-1 must appear)."""
    V = Vabs - U[owner]
    ang = np.arctan2(V[:, 1], V[:, 0])
    order = np.lexsort((ang, owner))
    V = V[order]
    cell = owner[order]
    lens = np.bincount(cell, minlength=Mu)
    start = np.concatenate(([0], np.cumsum(lens)[:-1]))
    nxt = np.arange(len(V)) + 1
    nxt[start + lens - 1] = start
    W = V[nxt]
    vx, vy, wx, wy = V[:, 0], V[:, 1], W[:, 0], W[:, 1]
    c = vx * wy - wx * vy
    area = 0.5 * np.bincount(cell, c, Mu)
    S = np.c_[np.bincount(cell, (vx + wx) * c, Mu),
              np.bincount(cell, (vy + wy) * c, Mu)] / 6.0
    e = (np.bincount(cell, (vx * vx + vx * wx + wx * wx) * c, Mu)
         + np.bincount(cell, (vy * vy + vy * wy + wy * wy) * c, Mu)) / 12.0
    return area, S, e, V, start, lens


def _finish(Y, U, first, area, S, e, V, start, lens, return_cells):
    M, Mu = len(Y), len(U)
    area_full = np.zeros(M)
    e_full = np.zeros(M)
    S_full = np.zeros((M, 2))
    area_full[first] = area
    e_full[first] = e
    S_full[first] = S
    with np.errstate(invalid="ignore", divide="ignore"):
        cen = Y + np.where(area_full[:, None] > 0,
                           S_full / area_full[:, None], 0.0)
    out = dict(area=area_full, centroid=cen, energy=e_full,
               G=float(e_full.sum()), grad=-2.0 * S_full, nduplicates=M - Mu)
    if return_cells:
        Vs = V + U[np.repeat(np.arange(Mu), lens)]
        polys = [None] * M
        for k in range(Mu):
            polys[first[k]] = Vs[start[k]:start[k] + lens[k]]
        out["cells"] = polys
    return out


def _unique(Y):
    U, first = np.unique(Y, axis=0, return_index=True)
    return U, first


def clipped_voronoi(Y, box, return_cells=False):
    """Y: (M,2) points strictly inside box=(x0,x1,y0,y1).

    Returns dict with area (M,), centroid (M,2), energy (M,), G, grad (M,2).
    Duplicate points: the first copy receives the cell, the others get an
    empty cell (this is the continuous limit of the energy).
    """
    Y = np.asarray(Y, dtype=float)
    box = tuple(float(b) for b in box)
    x0, x1, y0, y1 = box
    U, first = _unique(Y)
    Mu = len(U)
    allidx = np.arange(Mu)

    sides = None
    if Mu >= 4:
        try:
            D1 = Delaunay(U)
            cc, own = _incident(U, D1.simplices, Mu)
            hull = np.unique(D1.convex_hull)
            tol = 1e-9 * max(x1 - x0, y1 - y0)
            beyond = [cc[:, 0] <= x0 + tol, cc[:, 0] >= x1 - tol,
                      cc[:, 1] <= y0 + tol, cc[:, 1] >= y1 - tol]
            sides = [np.union1d(own[b], hull) for b in beyond]
        except QhullError:
            sides = None
    if sides is None:                       # few or collinear points
        sides = [allidx] * 4

    P = _reflect(U, sides, box)
    D2 = Delaunay(P)
    if np.any(D2.convex_hull < Mu):
        raise RuntimeError("unbounded Voronoi cell (point outside the box?)")
    Vabs, own = _incident(P, D2.simplices, Mu)
    area, S, e, V, start, lens = _integrate(U, Vabs, own, Mu)
    return _finish(Y, U, first, area, S, e, V, start, lens, return_cells)


def clipped_voronoi_reference(Y, box, return_cells=False):
    """Same as clipped_voronoi, mirroring all points (scipy.spatial.Voronoi)."""
    Y = np.asarray(Y, dtype=float)
    U, first = _unique(Y)
    Mu = len(U)
    P = _reflect(U, [np.arange(Mu)] * 4, box)
    vor = Voronoi(P)
    regs = [vor.regions[r] for r in vor.point_region[:Mu]]
    lens = np.fromiter(map(len, regs), dtype=np.int64, count=Mu)
    idx = np.fromiter((v for r in regs for v in r), dtype=np.int64,
                      count=int(lens.sum()))
    if (idx < 0).any():
        raise RuntimeError("unbounded Voronoi cell (point outside the box?)")
    own = np.repeat(np.arange(Mu), lens)
    area, S, e, V, start, lens = _integrate(U, vor.vertices[idx], own, Mu)
    return _finish(Y, U, first, area, S, e, V, start, lens, return_cells)


def cvt_energy(Y, box):
    return clipped_voronoi(Y, box)["G"]

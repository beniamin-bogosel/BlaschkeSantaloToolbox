"""Voronoi diagram restricted to a rectangle, with exact polygon integrals.

The cells of points y_i inside a box D are obtained by reflecting all points
across the four sides of D and computing an ordinary Voronoi diagram: for a
rectangle the (bounded) cells of the original points are then exactly the
Voronoi cells clipped to D.

For each cell V_i we return
    area_i     = |V_i|
    centroid_i = (1/|V_i|) int_{V_i} x dx
    energy_i   = int_{V_i} |x - y_i|^2 dx
and the CVT energy  G = sum_i energy_i  with gradient  dG/dy_i = 2|V_i|(y_i - c_i).
"""
import numpy as np
from scipy.spatial import Voronoi


def clipped_voronoi(Y, box, return_cells=False):
    """Y: (M,2) points strictly inside box=(x0,x1,y0,y1).

    Returns dict with area (M,), centroid (M,2), energy (M,), G, grad (M,2).
    Duplicate points: the first copy receives the cell, the others get an
    empty cell (this is the continuous limit of the energy).
    """
    Y = np.asarray(Y, dtype=float)
    M = len(Y)
    x0, x1, y0, y1 = box

    # handle exact duplicates
    U, first, inv = np.unique(Y, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Mu = len(U)

    X, Yc = U[:, 0], U[:, 1]
    P = np.vstack([U,
                   np.c_[2 * x0 - X, Yc], np.c_[2 * x1 - X, Yc],
                   np.c_[X, 2 * y0 - Yc], np.c_[X, 2 * y1 - Yc]])
    vor = Voronoi(P)
    regs = [vor.regions[r] for r in vor.point_region[:Mu]]
    lens = np.fromiter(map(len, regs), dtype=np.int64, count=Mu)
    idx = np.fromiter((v for r in regs for v in r), dtype=np.int64,
                      count=int(lens.sum()))
    if (idx < 0).any():
        raise RuntimeError("unbounded Voronoi cell (point outside the box?)")
    cell = np.repeat(np.arange(Mu), lens)

    # vertices relative to their site, sorted counter-clockwise per cell
    V = vor.vertices[idx] - U[cell]
    ang = np.arctan2(V[:, 1], V[:, 0])
    order = np.lexsort((ang, cell))
    V = V[order]
    start = np.concatenate(([0], np.cumsum(lens)[:-1]))
    nxt = np.arange(len(V)) + 1
    nxt[start + lens - 1] = start
    W = V[nxt]

    vx, vy, wx, wy = V[:, 0], V[:, 1], W[:, 0], W[:, 1]
    c = vx * wy - wx * vy
    area = 0.5 * np.bincount(cell, c, Mu)
    Sx = np.bincount(cell, (vx + wx) * c, Mu) / 6.0
    Sy = np.bincount(cell, (vy + wy) * c, Mu) / 6.0
    Ixx = np.bincount(cell, (vx * vx + vx * wx + wx * wx) * c, Mu) / 12.0
    Iyy = np.bincount(cell, (vy * vy + vy * wy + wy * wy) * c, Mu) / 12.0

    S = np.c_[Sx, Sy]                       # int_{V_i} (x - y_i) dx
    e = Ixx + Iyy                           # int_{V_i} |x - y_i|^2 dx

    # scatter back to the original (possibly duplicated) points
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
               G=float(e_full.sum()), grad=-2.0 * S_full,
               nduplicates=M - Mu)
    if return_cells:
        polys = [None] * M
        Vs = V + U[np.repeat(np.arange(Mu), lens)]
        for k in range(Mu):
            polys[first[k]] = Vs[start[k]:start[k] + lens[k]]
        out["cells"] = polys
    return out


def cvt_energy(Y, box):
    return clipped_voronoi(Y, box)["G"]

"""Extraction of the boundary of a diagram from (CVT) samples (Section 4.4).

The images of a CVT are nearly uniformly spread, so the Delaunay triangles
inside the diagram are close to equilateral, with circumradius about h/sqrt(3)
(h = local spacing). Triangles of the Delaunay triangulation (which covers the
convex hull) lying outside the diagram are long and/or flat. Starting from
the convex hull, triangles whose circumradius exceeds alpha * h_loc are peeled
off as long as they touch the current boundary; the boundary edges of the
remaining triangles are chained into closed loops. h_loc is the largest
nearest-neighbour distance at the vertices of the triangle (CVT samples are
denser along the boundary than inside, so the mean would under-estimate it).

Validated (alpha = 1.5) against the exact boundaries of the (tr, det) diagram
for d = 2 and of the Finsler-Hadwiger diagram, and against the conjectured
boundary for d = 3: Hausdorff distance below one sample spacing.

    b = extract_boundary(Y)          # Y: (M, 2) images
    b.loops                          # list of (k, 2) closed polylines (outer first)
    b.vertices                       # indices of the boundary samples
    distance_to_curve(b.loops[0], C) # compare with a reference curve C
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay, cKDTree


@dataclass
class Boundary:
    loops: list                       # closed polylines (k, 2), largest area first
    loop_indices: list                # indices into Y of the loop vertices
    triangles: np.ndarray             # kept Delaunay triangles (T, 3)
    area: float                       # area of the kept triangles
    spacing: float                    # median nearest-neighbour distance
    removed: int = 0                  # number of peeled triangles
    info: dict = field(default_factory=dict)

    @property
    def vertices(self):
        return np.unique(np.concatenate(self.loop_indices)) if self.loop_indices \
            else np.zeros(0, int)


def _circumradius(P):
    a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
    b = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    u, v = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area2 = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(area2 > 0, a * b * c / (2 * area2), np.inf)


def extract_boundary(Y, alpha=1.5, local=True, holes=False):
    """Boundary of the region covered by the points Y.

    alpha: a triangle is "outside" if its circumradius exceeds alpha * h,
      h = largest nearest-neighbour distance of its vertices (local=True) or
      the global median (local=False). Equilateral triangles have circumradius
      0.58 h; smaller alpha peels into the diagram, larger alpha keeps
      triangles bridging concave parts. Default 1.5.
    holes: also remove outside triangles not connected to the hull (diagrams
      with holes); by default only peel from the convex hull.
    """
    Y = np.asarray(Y, float)
    tri = Delaunay(Y)
    S, N = tri.simplices, tri.neighbors          # neighbors[t, k]: opposite vertex k
    nn = cKDTree(Y).query(Y, k=2)[0][:, 1]
    h = nn[S].max(1) if local else np.full(len(S), np.median(nn))
    bad = _circumradius(Y[S]) > alpha * h

    removed = np.zeros(len(S), bool)
    if holes:
        removed[:] = bad
    else:
        stack = [t for t in np.flatnonzero((N < 0).any(1)) if bad[t]]
        while stack:
            t = stack.pop()
            if removed[t]:
                continue
            removed[t] = True
            for t2 in N[t]:
                if t2 >= 0 and bad[t2] and not removed[t2]:
                    stack.append(t2)

    keep = ~removed
    # boundary edges of the kept triangles, oriented counter-clockwise
    edges = []
    for k in range(3):
        nb = N[:, k]
        out = keep & ((nb < 0) | removed[np.maximum(nb, 0)])
        a, b = S[out, (k + 1) % 3], S[out, (k + 2) % 3]
        edges.append(np.c_[a, b])
    E = np.vstack(edges)
    P = Y[S[keep]]
    loops_idx = _chain(E, Y)
    loops = [Y[l] for l in loops_idx]
    areas = [_poly_area(L) for L in loops]
    order = np.argsort(-np.abs(areas))
    loops = [loops[i] for i in order]
    loops_idx = [loops_idx[i] for i in order]
    u, v = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    return Boundary(loops, loops_idx, S[keep], float(area), float(np.median(nn)),
                    int(removed.sum()), dict(alpha=alpha, n_bad=int(bad.sum())))


def _poly_area(L):
    x, y = L[:, 0], L[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _chain(E, Y):
    """Chain undirected boundary edges into closed loops of vertex indices.
    At pinch vertices (degree > 2) the walk turns as sharply as possible."""
    adj = {}
    for a, b in E:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    used = set()
    loops = []
    for a0, b0 in E:
        if (a0, b0) in used or (b0, a0) in used:
            continue
        loop = [a0]
        prev, cur = a0, b0
        used.add((a0, b0))
        guard = 0
        while cur != a0 and guard <= len(E):
            loop.append(cur)
            cands = [c for c in adj[cur] if (cur, c) not in used and (c, cur) not in used]
            if not cands:
                break
            if len(cands) > 1:            # pinch point: smallest turning angle
                d0 = Y[cur] - Y[prev]
                ang = [np.arctan2(np.cross(d0, Y[c] - Y[cur]), np.dot(d0, Y[c] - Y[cur]))
                       for c in cands]
                nxt = cands[int(np.argmax(ang))]
            else:
                nxt = cands[0]
            used.add((cur, nxt))
            prev, cur = cur, nxt
            guard += 1
        loops.append(np.array(loop))
    return loops


def densify(C, step):
    """Resample a polyline C (closed if first != last is not required) so that
    consecutive points are at most `step` apart."""
    C = np.asarray(C, float)
    out = [C[:1]]
    for p, q in zip(C[:-1], C[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(q - p) / step)))
        t = np.linspace(0, 1, k + 1)[1:, None]
        out.append(p + t * (q - p))
    return np.vstack(out)


def distance_to_curve(A, B, closed=True):
    """Hausdorff distance and mean distance between polylines A and B."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if closed:
        A = np.vstack([A, A[:1]])
        B = np.vstack([B, B[:1]])
    step = 0.25 * min(np.median(np.linalg.norm(np.diff(A, axis=0), axis=1)),
                      np.median(np.linalg.norm(np.diff(B, axis=0), axis=1)))
    step = max(step, 1e-12)
    Ad, Bd = densify(A, step), densify(B, step)
    dAB = cKDTree(Bd).query(Ad)[0]
    dBA = cKDTree(Ad).query(Bd)[0]
    return dict(hausdorff=float(max(dAB.max(), dBA.max())),
                mean=float(0.5 * (dAB.mean() + dBA.mean())),
                max_A_to_B=float(dAB.max()), max_B_to_A=float(dBA.max()))

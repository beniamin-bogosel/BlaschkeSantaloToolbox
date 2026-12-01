"""Torsion of a convex polygon by P1 finite elements with Richardson
extrapolation in the mesh size (numpy / scipy only).

    -Delta w = 1 in K,  w = 0 on the boundary,   T = int_K w.

Mesh: a quality coarse mesh of the polygon (edges split into pieces of length
<= h0, an equilateral lattice of spacing h0 inside, kept >= h0/2 away from
the boundary, Delaunay; h0 = factor * min(diameter / 8, minimal width / 3)),
refined `levels - 1` times by midpoint refinement (every triangle into 4).
On each level the discrete torsion T_h = max_v 2 int v - int |grad v|^2 is
computed with P1 elements. With h halved at each level,
    T_h = T + c2 h^2 + c4 h^4 + ...
and the last three levels are combined to eliminate h^2 and h^4:
    T ~ (64 T_3 - 20 T_2 + T_1) / 45.
(The corner singularities add terms h^(2 pi / alpha), alpha the interior
angles, so the extrapolated error decreases like ~h^2.5..3, not h^6.)

Gradient with respect to the vertices: on each level, the derivative of T_h
with respect to every mesh node (envelope theorem: dT_h = 2 df.w - w' dK w,
closed form per element), contracted with a node velocity field for every
vertex j: its mean value coordinate lambda_j (Floater 2003), equal to the
hat function on the boundary, smooth inside, sum_j lambda_j = 1 and
sum_j lambda_j V_j = x. This is the exact derivative of T_h when the mesh
moves with these fields; the per-level gradients are extrapolated with the
same weights. Exact identities: sum_j G_j = 0 (translation), sum_j G_j.V_j =
4 T (dilation). The actual (remeshed) T differs from the moved-mesh T by the
discretization error, so central differences of T agree with G only to
that level.

Error indicator: |R(h2, h4) - R(h2)| (two extrapolations from the same
levels), and the observed order log2((T_1 - T_0)/(T_2 - T_1)) near 2.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay

FACTOR = 1.0             # coarse size h0 = FACTOR * min(diam / 8, width / 3)
LEVELS = 4               # coarse mesh + 3 midpoint refinements
MERGE = 1e-9             # vertices closer than MERGE * diameter are merged
MAX_COARSE = 4000        # refuse polygons whose coarse mesh would be larger (very thin)


def polygon_scales(V):
    E = np.roll(V, -1, 0) - V
    L = np.linalg.norm(E, axis=1)
    nrm = np.c_[E[:, 1], -E[:, 0]] / L[:, None]               # outward (ccw)
    width = min(np.max((V - V[i]) @ -nrm[i]) for i in range(len(V)))
    diam = max(np.linalg.norm(V - V[i], axis=1).max() for i in range(len(V)))
    return width, diam, nrm


def quality_mesh(V, h0):
    """Delaunay mesh of the convex polygon V (ccw). Returns nodes P, triangles
    T (ccw) and for every node the boundary edge it lies on (-1: interior)
    and its parameter t on that edge (vertex i: edge i, t = 0)."""
    k = len(V)
    E = np.roll(V, -1, 0) - V
    L = np.linalg.norm(E, axis=1)
    _, _, nrm = polygon_scales(V)
    B, be, bt = [], [], []
    for i in range(k):
        t = np.linspace(0, 1, max(1, int(np.ceil(L[i] / h0))), endpoint=False)
        B.append(V[i] + t[:, None] * E[i])
        be.append(np.full(len(t), i))
        bt.append(t)
    B, be, bt = np.vstack(B), np.concatenate(be), np.concatenate(bt)
    lo, hi = V.min(0), V.max(0)
    ys = np.arange(lo[1], hi[1] + h0, h0 * np.sqrt(3) / 2)
    G = np.vstack([np.c_[xs, np.full_like(xs, y)] for j, y in enumerate(ys)
                   for xs in [np.arange(lo[0] + (j % 2) * h0 / 2, hi[0] + h0, h0)]])
    d = np.min(np.stack([(G - V[i]) @ -nrm[i] for i in range(k)], 1), axis=1)
    G = G[d > 0.5 * h0]
    P = np.vstack([B, G])
    T = Delaunay(P).simplices
    x, y = P[T][..., 0], P[T][..., 1]
    a = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    keep = np.abs(a) > 1e-12 * h0 ** 2
    T, a = T[keep], a[keep]
    T[a < 0] = T[a < 0][:, [0, 2, 1]]
    if len(np.unique(T)) != len(P):
        raise RuntimeError("mesh: boundary points dropped by the triangulation")
    edge = np.r_[be, np.full(len(G), -1)]
    tpar = np.r_[bt, np.zeros(len(G))]
    return P, T, edge, tpar


def refine(P, T, edge, tpar, k, V=None):
    """Midpoint refinement; boundary edge information carried over.
    V (the polygon): midpoints of mesh edges joining boundary nodes of two
    adjacent polygon edges (not through their common vertex) are tested
    geometrically. Such a mesh edge lies on the boundary when the common
    vertex is flat (collinear neighbours, possibly reflex by round-off: the
    Delaunay triangulation then skips it with a zero-area sliver)."""
    E = np.vstack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]])
    E.sort(axis=1)
    Eu, inv = np.unique(E, axis=0, return_inverse=True)
    m = len(T)
    mid = len(P) + inv.ravel().reshape(3, m).T
    P2 = np.vstack([P, P[Eu].mean(1)])
    a, b, c = T.T
    ma, mb, mc = mid.T
    T2 = np.vstack([np.c_[a, mc, mb], np.c_[mc, b, ma], np.c_[mb, ma, c], np.c_[ma, mb, mc]])
    # a midpoint is on boundary edge e if both ends are (vertex i is on edges i and i-1)
    e0, e1 = edge[Eu[:, 0]], edge[Eu[:, 1]]
    t0, t1 = tpar[Eu[:, 0]], tpar[Eu[:, 1]]
    newe = np.full(len(Eu), -1)
    newt = np.zeros(len(Eu))
    both = (e0 >= 0) & (e1 >= 0)
    # same edge: average t; one end a vertex (t = 0) of the next edge: t = 1 there
    same = both & (e0 == e1)
    newe[same] = e0[same]
    newt[same] = (t0[same] + t1[same]) / 2
    nxt = both & (e1 == (e0 + 1) % k) & (t1 == 0)          # end 1 is vertex e0+1
    newe[nxt] = e0[nxt]
    newt[nxt] = (t0[nxt] + 1) / 2
    prv = both & (e0 == (e1 + 1) % k) & (t0 == 0)          # end 0 is vertex e1+1
    newe[prv] = e1[prv]
    newt[prv] = (t1[prv] + 1) / 2
    if V is not None:
        rest = np.flatnonzero(both & (newe < 0))
        if len(rest):                                  # test against every polygon edge
            Xm = P[Eu[rest]].mean(1)
            for e in range(k):
                A, AB = V[e], V[(e + 1) % k] - V[e]
                L = np.linalg.norm(AB)
                t = (Xm - A) @ AB / L ** 2
                dist = np.abs(AB[0] * (Xm - A)[:, 1] - AB[1] * (Xm - A)[:, 0]) / L
                on = (newe[rest] < 0) & (dist <= 1e-10 * L) & (t >= -1e-10) & (t <= 1 + 1e-10)
                newe[rest[on]] = e
                newt[rest[on]] = np.clip(t[on], 0.0, 1.0)
    # otherwise an interior edge joining two boundary nodes of different edges: interior
    return P2, T2, np.r_[edge, newe], np.r_[tpar, newt]


def p1_solve(P, T, interior):
    """P1 torsion: T_h, nodal solution w and the derivative of T_h with
    respect to the node coordinates (envelope theorem)."""
    x, y = P[T][..., 0], P[T][..., 1]
    b = np.c_[y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]]
    c = np.c_[x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]]
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area[:, None, None])
    n = len(P)
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(T, 3, axis=1).ravel(), np.tile(T, 3).ravel())),
                      shape=(n, n))
    f = np.bincount(T.ravel(), np.repeat(area / 3, 3), minlength=n)
    w = np.zeros(n)
    w[interior] = spla.spsolve(K[interior][:, interior].tocsc(), f[interior])
    Th = f @ w
    # dT_h = 2 df.w - w' dK w, element by element; per element with u = w[T]:
    #   2 df.w = 2/3 d(area) sum(u),  w'Kw = (|B u|^2) / (4 area), B u = (b.u, c.u)
    u = w[T]
    bu, cu = (b * u).sum(1), (c * u).sum(1)
    s = u.sum(1)
    # d(area)/d(x_j, y_j) = (b_j, c_j)/2;  d(b.u)/dy: b = (y1-y2, y2-y0, y0-y1)
    dA = 0.5 * np.stack([b, c], -1)                                    # (m, 3, 2)
    dbu_dy = np.c_[u[:, 2] - u[:, 1], u[:, 0] - u[:, 2], u[:, 1] - u[:, 0]]   # d(b.u)/dy_j
    dcu_dx = -dbu_dy                                                   # d(c.u)/dx_j
    q = bu ** 2 + cu ** 2
    dq = np.zeros_like(dA)
    dq[..., 1] = 2 * bu[:, None] * dbu_dy
    dq[..., 0] = 2 * cu[:, None] * dcu_dx
    dE = (2.0 / 3.0) * s[:, None, None] * dA \
        - (dq / (4 * area[:, None, None]) - q[:, None, None] * dA / (4 * area[:, None, None] ** 2))
    g = np.zeros((n, 2))
    np.add.at(g, T.ravel(), dE.reshape(-1, 2))
    return Th, w, g


def mean_value_coordinates(V, X):
    """lambda (len(X), k) of the points X strictly inside the convex polygon V."""
    D = V[None, :, :] - X[:, None, :]                                  # (n, k, 2)
    r = np.linalg.norm(D, axis=2)
    Dn = np.roll(D, -1, axis=1)
    cross = D[..., 0] * Dn[..., 1] - D[..., 1] * Dn[..., 0]
    dot = (D * Dn).sum(2)
    tan_half = cross / (r * np.roll(r, -1, axis=1) + dot)            # tan(alpha_i / 2)
    w = (np.roll(tan_half, 1, axis=1) + tan_half) / r
    lam = w / w.sum(1, keepdims=True)
    if not np.all(np.isfinite(lam)):
        raise RuntimeError("mean value coordinates: node on the boundary")
    return lam


def node_velocities(V, P, edge, tpar):
    """lambda_j at every node: hat functions on the boundary, mean value
    coordinates inside. (n, k)"""
    k = len(V)
    lam = np.zeros((len(P), k))
    bd = edge >= 0
    ib = np.flatnonzero(bd)
    e, t = edge[ib], tpar[ib]
    lam[ib, e] = 1 - t
    lam[ib, (e + 1) % k] += t
    ii = np.flatnonzero(~bd)
    lam[ii] = mean_value_coordinates(V, P[ii])
    return lam


def _merge_close(V, tol):
    """Merge consecutive vertices closer than tol. Returns the merged polygon
    and, for every original vertex, the index of its merged vertex."""
    owner = np.zeros(len(V), int)
    keep = [0]
    for i in range(1, len(V)):
        if np.linalg.norm(V[i] - V[keep[-1]]) > tol:
            keep.append(i)
        owner[i] = len(keep) - 1
    if len(keep) > 1 and np.linalg.norm(V[keep[-1]] - V[0]) <= tol:   # wrap-around
        owner[owner == len(keep) - 1] = 0
        keep.pop()
    return V[keep], owner


def torsion(V, factor=FACTOR, levels=LEVELS):
    """T of the convex polygon V (k, 2) (counter-clockwise), its gradient
    (k, 2) with respect to the vertices and an error indicator (relative)."""
    V = np.asarray(V, float)
    diam0 = max(np.linalg.norm(V - V[i], axis=1).max() for i in range(len(V)))
    W, owner = _merge_close(V, MERGE * diam0)
    c = W.mean(0)
    s = diam0
    Wn = (W - c) / s
    width, diam, _ = polygon_scales(Wn)
    h0 = factor * min(diam / 8, width / 3)
    area = 0.5 * np.sum(Wn[:, 0] * np.roll(Wn[:, 1], -1) - np.roll(Wn[:, 0], -1) * Wn[:, 1])
    perim = np.linalg.norm(np.roll(Wn, -1, 0) - Wn, axis=1).sum()
    if not area > 0 or 2.3 * area / h0 ** 2 + perim / h0 + len(Wn) > MAX_COARSE:
        raise ValueError(f"FEM: polygon too thin for the coarse mesh (width/diam = {width / diam:.1e})")
    k = len(Wn)
    P, T, edge, tpar = quality_mesh(Wn, h0)
    Ts, Gs = [], []
    with np.errstate(divide="ignore", invalid="ignore"):     # checked below
        for lev in range(levels):
            if lev > 0:
                P, T, edge, tpar = refine(P, T, edge, tpar, k, Wn)
            interior = np.flatnonzero(edge < 0)
            Th, _, g = p1_solve(P, T, interior)
            lam = node_velocities(Wn, P, edge, tpar)
            Ts.append(Th)
            Gs.append(lam.T @ g)                                       # (k, 2)
    if not (np.all(np.isfinite(Ts)) and all(np.all(np.isfinite(g)) for g in Gs)):
        raise RuntimeError("FEM: non-finite result (degenerate mesh)")
    T1, T2, T3 = Ts[-3:]
    G1, G2, G3 = Gs[-3:]
    Tx = (64 * T3 - 20 * T2 + T1) / 45
    Gx = (64 * G3 - 20 * G2 + G1) / 45
    err = abs(Tx - (4 * T3 - T2) / 3) / abs(Tx)
    # merged vertices: the gradient of a merged vertex is split between the
    # original vertices that coincide (each moves its own adjacent edge;
    # half each is the symmetric choice, exact as the edge length -> 0)
    G = np.zeros((len(V), 2))
    cnt = np.bincount(owner, minlength=k)
    G[:] = Gx[owner] / cnt[owner, None]
    return Tx * s ** 4, G * s ** 3, err

"""User code for the tutorial (independent of bscvt): convex polygons with N
prescribed outer normals r_i = (cos, sin)(2 pi i/N), described by their
support values p_i (distance of the supporting line from the origin).

The vertex between the edges i-1 and i is
    V_i = p_i r_i + tau_i t_i,  tau_i = (p_i cos h - p_{i-1}) / sin h,
t_i = (-sin, cos)(2 pi i/N), h = 2 pi/N, and the polygon is convex if and
only if every edge length
    l_i = (p_{i+1} + p_{i-1} - 2 cos(h) p_i) / sin h
is nonnegative: N linear inequalities on p. On this set the area A, the
perimeter P = sum_i l_i (linear in p) and the polar moment of inertia W
about the centroid are smooth functions of p (polynomials in the vertices,
which are linear in p), also where edges have zero length.

    F_and_jac(X) -> Y (M, 2), J (M, 2, N)    vectorized over samples X (M, N)
    f(p) -> (y, J)                            one sample (for bscvt.UserFunction)
    y = (4 pi A / P^2, A^2 / (2 pi W))

Both coordinates equal 1 for the disk and are invariant under translations
and dilations.
"""
import numpy as np


def frame(N):
    th = 2 * np.pi * np.arange(N) / N
    return 2 * np.pi / N, np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]


def convexity(N):
    """(A, b) with A p <= b  <=>  all edge lengths >= 0."""
    h, _, _ = frame(N)
    C = -2 * np.cos(h) * np.eye(N) + np.roll(np.eye(N), 1, 1) + np.roll(np.eye(N), -1, 1)
    return -C, np.zeros(N)


def vertex_map(N):
    """B (N, 2, N) with V = B p (vertices linear in the support values)."""
    h, r, t = frame(N)
    B = np.zeros((N, 2, N))
    i = np.arange(N)
    B[i, :, i] = r + t * np.cos(h) / np.sin(h)
    B[i, :, (i - 1) % N] = -t / np.sin(h)
    return B


def vertices(p):
    """Vertices (N, 2) of one polygon, counter-clockwise."""
    p = np.asarray(p, float)
    return vertex_map(len(p)) @ p


def moments(V):
    """For polygons V (M, k, 2): area A, first moments S (M, 2) and polar
    moment about the origin W0, with their gradients with respect to the
    vertices: (M, k, 2), (M, 2, k, 2), (M, k, 2)."""
    U = np.roll(V, -1, 1)                                   # next vertex
    x0, y0, x1, y1 = V[..., 0], V[..., 1], U[..., 0], U[..., 1]
    c = x0 * y1 - x1 * y0                                   # edge cross products
    dc0 = np.stack([y1, -x1], -1)                           # dc / d(start vertex)
    dc1 = np.stack([-y0, x0], -1)                           # dc / d(end vertex)

    def grad(da0, da1):          # gradient of sum_i a_i(v_i, v_{i+1}) from its partials
        return da0 + np.roll(da1, 1, 1)

    A = 0.5 * c.sum(1)
    gA = grad(0.5 * dc0, 0.5 * dc1)
    S = np.empty(V.shape[:1] + (2,))
    gS = np.empty(V.shape[:1] + (2,) + V.shape[1:])
    for k in range(2):                                      # S_k = sum c (v0_k + v1_k) / 6
        s = (V[..., k] + U[..., k])[..., None]
        e = np.zeros(2)
        e[k] = 1.0
        S[:, k] = (c * s[..., 0]).sum(1) / 6
        gS[:, k] = grad((dc0 * s + c[..., None] * e) / 6, (dc1 * s + c[..., None] * e) / 6)
    q = (x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1)[..., None]
    W0 = (c * q[..., 0]).sum(1) / 12
    dq0 = np.stack([2 * x0 + x1, 2 * y0 + y1], -1)
    dq1 = np.stack([x0 + 2 * x1, y0 + 2 * y1], -1)
    gW0 = grad((dc0 * q + c[..., None] * dq0) / 12, (dc1 * q + c[..., None] * dq1) / 12)
    return A, gA, S, gS, W0, gW0


def F_and_jac(X):
    """(4 pi A/P^2, A^2/(2 pi W)) (M, 2) and the Jacobian (M, 2, N) for
    support values X (M, N). Degenerate polygons (a point, or a segment:
    area < 1e-8 diam^2, where W = W0 - |S|^2/A loses all accuracy) give NaN:
    the toolbox treats them as failed evaluations."""
    X = np.atleast_2d(np.asarray(X, float))
    M, N = X.shape
    h, _, _ = frame(N)
    B = vertex_map(N)
    V = np.einsum("kdn,mn->mkd", B, X)
    A, gA, S, gS, W0, gW0 = moments(V)
    with np.errstate(divide="ignore", invalid="ignore"):
        diam = np.ptp(V, axis=1).max(1)                     # ~ diameter (within sqrt 2)
        bad = ~(A > 1e-8 * diam**2)                         # a point or (nearly) a segment
        A = np.where(bad, np.nan, A)
        SS = np.einsum("mk,mk->m", S, S)
        W = W0 - SS / A                                     # moment about the centroid
        gW = gW0 - (2 * np.einsum("mk,mkjd->mjd", S, gS) * A[:, None, None]
                    - SS[:, None, None] * gA) / A[:, None, None] ** 2
        P = 2 * np.tan(h / 2) * X.sum(1)                    # sum of the edge lengths
        dP = 2 * np.tan(h / 2)                              # dP/dp_i, the same for all i
        dA = np.einsum("mkd,kdn->mn", gA, B)
        dW = np.einsum("mkd,kdn->mn", gW, B)
        Y = np.c_[4 * np.pi * A / P**2, A**2 / (2 * np.pi * W)]
        Jx = 4 * np.pi * (dA / P[:, None] ** 2 - 2 * (A * dP / P**3)[:, None])
        Jy = (2 * (A * W)[:, None] * dA - (A**2)[:, None] * dW) / (2 * np.pi * W[:, None] ** 2)
    return Y, np.stack([Jx, Jy], 1)


def f(p):
    """One sample: (y (2,), J (2, N)); raises on degenerate polygons
    (module level, so that worker processes of bscvt.UserFunction can import it)."""
    Y, J = F_and_jac(np.asarray(p, float)[None])
    if not np.all(np.isfinite(Y)):
        raise ValueError("degenerate polygon")
    return Y[0], J[0]


def F_of_vertices(V):
    """(4 pi A/P^2, A^2/(2 pi W)) of one polygon given by its vertices (k, 2),
    counter-clockwise (for reference points such as regular polygons)."""
    V = np.asarray(V, float)[None]
    A, _, S, _, W0, _ = moments(V)
    P = np.linalg.norm(np.roll(V, -1, 1) - V, axis=2).sum(1)
    W = W0 - np.sum(S * S, 1) / A
    return np.r_[4 * np.pi * A / P**2, A**2 / (2 * np.pi * W)]


def regular_polygons(ks=range(3, 9)):
    """Images of the regular k-gons, (len(ks), 2)."""
    out = []
    for k in ks:
        t = 2 * np.pi * np.arange(k) / k
        out.append(F_of_vertices(np.c_[np.cos(t), np.sin(t)]))
    return np.array(out)

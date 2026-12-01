"""Polygon functionals with gradients with respect to the vertices.

All functions take vertices V of shape (M, m, 2) (M polygons with m vertices,
counter-clockwise, closed implicitly) and return values (M,) and gradients
(M, m, 2). Useful for shape problems whose polygon vertices depend on the
parameters: chain with dV/dx.
"""
import numpy as np


def _edges(V):
    W = np.roll(V, -1, axis=1)          # next vertex
    c = V[..., 0] * W[..., 1] - W[..., 0] * V[..., 1]
    return W, c


def area(V):
    """Signed area (positive for counter-clockwise polygons)."""
    W, c = _edges(V)
    A = 0.5 * c.sum(1)
    Wm = np.roll(V, 1, axis=1)          # previous vertex
    g = 0.5 * np.stack([W[..., 1] - Wm[..., 1], Wm[..., 0] - W[..., 0]], -1)
    return A, g


def first_moment(V):
    """S = int_P x dx (M, 2) (the centroid is S / A) and its gradient
    (M, 2, m, 2) with respect to the vertices."""
    W, c = _edges(V)
    # d c / d(start vertex) = (y1, -x1),  d c / d(end vertex) = (-y0, x0)
    dc0 = np.stack([W[..., 1], -W[..., 0]], -1)
    dc1 = np.stack([-V[..., 1], V[..., 0]], -1)
    S = np.empty(V.shape[:1] + (2,))
    gS = np.empty(V.shape[:1] + (2,) + V.shape[1:])
    for k in range(2):                       # S_k = sum_i c_i (v_i,k + v_{i+1},k) / 6
        s = (V[..., k] + W[..., k])[..., None]
        e = np.zeros(2)
        e[k] = 1.0
        S[:, k] = (c * s[..., 0]).sum(1) / 6.0
        ds = (dc0 * s + c[..., None] * e) / 6.0
        de = (dc1 * s + c[..., None] * e) / 6.0
        gS[:, k] = ds + np.roll(de, 1, axis=1)
    return S, gS


def polar_moment(V):
    """W = int_P |x|^2 dx (moment of inertia about the origin)."""
    W, c = _edges(V)
    x0, y0, x1, y1 = V[..., 0], V[..., 1], W[..., 0], W[..., 1]
    q = x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1
    val = (c * q).sum(1) / 12.0
    # derivative of edge i = (v_i, v_{i+1}) w.r.t. its start and end points
    ds = np.stack([q * y1 + c * (2 * x0 + x1), -q * x1 + c * (2 * y0 + y1)], -1)
    de = np.stack([-q * y0 + c * (x0 + 2 * x1), q * x0 + c * (y0 + 2 * y1)], -1)
    g = (ds + np.roll(de, 1, axis=1)) / 12.0
    return val, g


def chain_length(V, closed=False):
    """Length of the polyline V[:, 0] -> ... -> V[:, -1] (-> V[:, 0] if closed)."""
    W = np.roll(V, -1, axis=1) if closed else V[:, 1:]
    U = V if closed else V[:, :-1]
    d = W - U
    L = np.sqrt(np.sum(d * d, -1))
    u = d / np.where(L > 0, L, 1.0)[..., None]
    g = np.zeros_like(V)
    if closed:
        g += -u + np.roll(u, 1, axis=1)
    else:
        g[:, :-1] -= u
        g[:, 1:] += u
    return L.sum(1), g

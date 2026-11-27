"""Smoothed (A, D, r) for hulls of m points (user-side smoothing).

User code for the optional smoothing of bscvt.UserFunction:

    p = bscvt.UserFunction(adr_s, n=24, lb=-1, ub=1, smoothing=200)

adr_s(x, p) is the smoothed map (power means with exponent p replacing the
maxima D and r), adr_s(x, None) the exact one (examples/user_adr/adr.py).
adr_tie(x): exact values with the Jacobian of the smoothed map (weights spread
over the nearly tied pieces), for the experiments of docs/investigations.tex.

D_p = (sum_{i<j} d_ij^p)^(1/p)                      >= D, relative bias <= npairs^(1/p)
r_p = max_c (sum_e s_e(c)^(-p))^(-1/p),  s_e = b_e - n_e.c  (distance to edge e)
                                                    <= r, relative bias <= k^(1/p)
Both are homogeneous of degree 1 (scale invariance kept) and smooth in the
points away from hull changes; the gradient of r_p spreads over all edges with
weights (r_p / s_e)^(p+1) (envelope theorem: c drops out).
"""
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "user_adr"))
from adr import ROT, adr as adr_exact  # noqa: E402,F401

P_TIE = 100                                  # exponent used by adr_tie


def _inradius_smooth(N, b, c0, p):
    """max_c (sum (b - N c)^(-p))^(-1/p) by damped Newton on log of the sum."""
    c = c0.copy()
    for _ in range(60):
        s = b - N @ c
        if np.any(s <= 0):
            raise RuntimeError("centre left the polygon")
        smin = s.min()
        q = (smin / s) ** p                   # scaled s^-p
        S = q.sum()
        # phi(c) = log sum s^-p  (minimize); grad = p sum s^-p-1 n / sum s^-p
        w = q / s
        g = p * (N.T @ w) / S
        Hm = p * (p + 1) * (N.T * (q / s ** 2)) @ N / S - np.outer(g, g)
        try:
            dc = -np.linalg.solve(Hm + 1e-14 * np.eye(2), g)
        except np.linalg.LinAlgError:
            dc = -g
        t = 1.0
        phi0 = np.log(S) - p * np.log(smin)
        while t > 1e-10:
            cn = c + t * dc
            sn = b - N @ cn
            if np.all(sn > 0):
                mn = sn.min()
                phin = np.log(((mn / sn) ** p).sum()) - p * np.log(mn)
                if phin <= phi0 + 1e-4 * t * (g @ dc):
                    break
            t *= 0.5
        c = cn
        if np.linalg.norm(t * dc) < 1e-13:
            break
    s = b - N @ c
    smin = s.min()
    r = smin * ((smin / s) ** p).sum() ** (-1 / p)
    wr = (r / s) ** (p + 1)                   # d r / d s_e
    return r, c, wr


def area_diameter_inradius_smooth(P, p):
    m = len(P)
    hull = ConvexHull(P)
    h = hull.vertices
    V = P[h]
    k = len(h)
    Vn, Vp = np.roll(V, -1, 0), np.roll(V, 1, 0)
    A = 0.5 * np.sum(V[:, 0] * Vn[:, 1] - Vn[:, 0] * V[:, 1])
    gA = 0.5 * np.c_[Vn[:, 1] - Vp[:, 1], Vp[:, 0] - Vn[:, 0]]

    diff = V[:, None] - V[None]
    Dm = np.linalg.norm(diff, axis=2)
    iu = np.triu_indices(k, 1)
    d = Dm[iu]
    dmax = d.max()
    S = ((d / dmax) ** p).sum()
    D = dmax * S ** (1 / p)
    wpair = (d / D) ** (p - 1)                # dD/dd_ij
    gD = np.zeros((k, 2))
    u = diff[iu] / d[:, None]
    np.add.at(gD, iu[0], wpair[:, None] * u)
    np.add.at(gD, iu[1], -wpair[:, None] * u)

    T = Vn - V
    L = np.linalg.norm(T, axis=1)
    T = T / L[:, None]
    N = T @ ROT.T
    b = np.sum(N * V, axis=1)
    r, c, wr = _inradius_smooth(N, b, V.mean(0), p)
    gr = np.zeros((k, 2))
    for e in range(k):
        a, bn = e, (e + 1) % k
        Pt = np.eye(2) - np.outer(T[e], T[e])
        g = Pt.T @ ROT.T @ (c - V[e]) / L[e]
        gr[a] += wr[e] * (N[e] + g)
        gr[bn] += wr[e] * (-g)
    G = np.zeros((3, m, 2))
    G[0, h], G[1, h], G[2, h] = gA, gD, gr
    return A, D, r, G


def adr_s(x, p=None):
    """(2r/D, pi r^2/A) and Jacobian; smoothed with exponent p (None: exact)."""
    if p is None:
        return adr_exact(x)
    P = np.asarray(x, float).reshape(-1, 2)
    s = np.ptp(P, axis=0).max()
    if s <= 1e-12:
        raise ValueError("all points coincide")
    Q = (P - P.mean(0)) / s
    A, D, r, (gA, gD, gr) = area_diameter_inradius_smooth(Q, p)
    if A <= 1e-10:
        raise ValueError("degenerate (flat) convex hull")
    X = 2 * r / D
    Y = np.pi * r ** 2 / A
    Jx = 2 * gr / D - 2 * r / D ** 2 * gD
    Jy = 2 * np.pi * r / A * gr - np.pi * r ** 2 / A ** 2 * gA
    return np.array([X, Y]), np.vstack([Jx.ravel(), Jy.ravel()]) / s


def adr_tie(x):
    """Exact values; Jacobian of the smoothed map (weights spread over near ties)."""
    y, _ = adr_exact(x)
    try:
        _, J = adr_s(x, P_TIE)
    except RuntimeError:
        _, J = adr_exact(x)
    return y, J

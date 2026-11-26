"""Refinement procedures of Section 4.2.

refine_spheres:  (a) for each sample x0 with DF(x0) of full rank, add the
    points x0 + r W theta_j, theta_j uniformly spread on the unit circle,
    W = pseudo-inverse of DF(x0) (so that DF(x0) W = I); only admissible points
    are kept. r_i = factor * (distance from F(x_i) to its nearest neighbour).
refine_delaunay: (b) midpoints of Delaunay edges of the images whose length
    is within [lo, hi] * mean edge length, realized by solving (2.7).
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .projection import project


def nearest_neighbor_distance(Y):
    d, _ = cKDTree(Y).query(Y, k=2)
    return d[:, 1]


def refine_spheres(problem, X, nadd=5, factor=0.25, smin=1e-3, rotate=False,
                   seed=None):
    """Returns (Xnew, info). Xnew contains X followed by the added samples."""
    X = np.asarray(X, float)
    M, n = X.shape
    lb = np.broadcast_to(np.asarray(problem.lb, float), (n,))
    ub = np.broadcast_to(np.asarray(problem.ub, float), (n,))
    Y, J = problem.F_and_jac(X)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)     # J = U S Vt, Vt: (M,2,n)
    ok = S.min(1) > smin
    W = np.einsum("mkn,mk,mlk->mnl", Vt, 1.0 / np.maximum(S, 1e-300), U)  # (M,n,2)
    r = factor * nearest_neighbor_distance(Y)
    th = 2 * np.pi * np.arange(nadd) / nadd
    if rotate:
        th = th[None, :] + np.random.default_rng(seed).uniform(0, 2 * np.pi, (M, 1))
    else:
        th = np.broadcast_to(th, (M, nadd))
    dirs = np.stack([np.cos(th), np.sin(th)], -1)          # (M,nadd,2)
    Z = X[:, None, :] + r[:, None, None] * np.einsum("mnl,mjl->mjn", W, dirs)
    adm = np.all((Z >= lb) & (Z <= ub), axis=2) & ok[:, None]
    new = Z[adm]
    info = dict(n_full_rank=int(ok.sum()), n_added=len(new),
                n_rejected=int(ok.sum() * nadd - len(new)))
    return np.vstack([X, new]), info


def delaunay_edges(Y):
    tri = Delaunay(Y).simplices
    E = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return np.unique(np.sort(E, 1), axis=0)


def refine_delaunay(problem, X, lo=0.5, hi=1.5, eps=1e-3, tol=None):
    """Returns (Xnew, info). Added samples realize the edge midpoints (2.7)."""
    X = np.asarray(X, float)
    Y = problem.F(X)
    E = delaunay_edges(Y)
    L = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1)
    m = L.mean()
    sel = (L >= lo * m) & (L <= hi * m)
    E = E[sel]
    C = 0.5 * (Y[E[:, 0]] + Y[E[:, 1]])
    X0 = 0.5 * (X[E[:, 0]] + X[E[:, 1]])
    Xm, pinfo = project(problem, X0, C, eps=eps, return_info=True)
    res = pinfo["residual"]
    keep = np.ones(len(Xm), bool) if tol is None else res <= tol
    info = dict(n_edges=len(L), n_selected=int(sel.sum()), n_added=int(keep.sum()),
                residual_max=float(res.max()) if len(res) else 0.0)
    return np.vstack([X, Xm[keep]]), info

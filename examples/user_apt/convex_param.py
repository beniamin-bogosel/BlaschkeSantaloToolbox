"""Parametrizations of convex polygons (user code, independent of bscvt).

Each map returns the vertices V (k, 2), counter-clockwise, and their
derivatives dV (k, 2, n) with respect to the n parameters.

support (Bogosel, arXiv 2203.06981, Section 2): p in R^N, theta_i = 2 pi i/N,
    h = 2 pi / N,  A_i = p_i r_i + q_i t_i,  q_i = (p_{i+1} - p_{i-1}) / (2 sin h),
    r_i = (cos, sin)(theta_i), t_i = (-sin, cos)(theta_i); convex if
    p_{i+1} + p_{i-1} - 2 cos(h) p_i >= 0 (N linear inequalities, eq. (17)).
    Vertices are linear in p; a zero left-hand side is a corner (several A_i
    coincide).
gauge (same paper, Section 5): gamma in R^N, gamma_i > 0, A_i = r_i / gamma_i;
    convex if gamma_{i+1} + gamma_{i-1} - 2 cos(h) gamma_i >= 0 (eq. (30)).
snn (Martinet, arXiv 2605.03520): gauge p(u) = beta LSE(W^T u), W (2, m),
    beta = exp(b), sampled at Nq unit vectors u_k: A_k = u_k / p(u_k). The
    polygon is inscribed in a convex set, hence convex, for every parameter
    value; no constraints (p > 0 is required: sum_i exp(w_i.u) > 1).
    Parameters: (W.ravel(), b).

convexity_matrix(N): C (N, N) with the constraints C x >= 0 (support, gauge).
"""
import numpy as np


def angles(N):
    th = 2 * np.pi * np.arange(N) / N
    return th, np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]


def convexity_matrix(N):
    h = 2 * np.pi / N
    C = -2 * np.cos(h) * np.eye(N)
    idx = np.arange(N)
    C[idx, (idx + 1) % N] += 1
    C[idx, (idx - 1) % N] += 1
    return C


def support(p):
    p = np.asarray(p, float)
    N = len(p)
    _, r, t = angles(N)
    s2 = 2 * np.sin(2 * np.pi / N)
    q = (np.roll(p, -1) - np.roll(p, 1)) / s2
    V = p[:, None] * r + q[:, None] * t
    dV = np.zeros((N, 2, N))
    i = np.arange(N)
    dV[i, :, i] = r
    dV[i, :, (i + 1) % N] += t / s2
    dV[i, :, (i - 1) % N] -= t / s2
    return V, dV


def gauge(g):
    g = np.asarray(g, float)
    N = len(g)
    _, r, _ = angles(N)
    V = r / g[:, None]
    dV = np.zeros((N, 2, N))
    i = np.arange(N)
    dV[i, :, i] = -r / g[:, None] ** 2
    return V, dV


def snn(params, Nq=96):
    params = np.asarray(params, float)
    m = (len(params) - 1) // 2
    W = params[:2 * m].reshape(2, m)
    beta = np.exp(params[-1])
    _, u, _ = angles(Nq)
    z = u @ W                                            # (Nq, m)
    zmax = z.max(1, keepdims=True)
    e = np.exp(z - zmax)
    S = e.sum(1, keepdims=True)
    lse = (zmax + np.log(S))[:, 0]
    if np.any(lse <= 0):
        raise ValueError("snn: gauge not positive (origin not inside)")
    p = beta * lse
    soft = e / S                                         # d lse / d z
    V = u / p[:, None]
    # dp/dW[a, i] = beta soft_i u_a ; dp/db = p
    dp = np.zeros((Nq, 2 * m + 1))
    dp[:, :2 * m] = beta * (u[:, :, None] * soft[:, None, :]).reshape(Nq, 2 * m)
    dp[:, -1] = p
    dV = -(u / p[:, None] ** 2)[:, :, None] * dp[:, None, :]
    return V, dV


# --- conversions from a convex polygon P (k, 2), counter-clockwise ---------

def support_of_polygon(P, N, center=None):
    """Samples of the support function (Proposition 2.5: they satisfy (17))
    with respect to `center` (default: vertex mean)."""
    c = P.mean(0) if center is None else center
    _, r, _ = angles(N)
    return ((P - c) @ r.T).max(0)


def radial_of_polygon(P, N, center=None):
    """Radial function of the convex polygon P at theta_i, from `center`."""
    c = P.mean(0) if center is None else center
    _, r, _ = angles(N)
    Q = P - c
    E = np.roll(Q, -1, 0) - Q
    nrm = np.c_[E[:, 1], -E[:, 0]]
    d = (Q * nrm).sum(1)                                  # n_j . x = d_j on edge j (> 0)
    rn = r @ nrm.T                                        # (N, k)
    with np.errstate(divide="ignore"):
        rho = np.where(rn > 0, d[None, :] / rn, np.inf)
    return rho.min(1)


def snn_of_polygon(P, m, beta=0.05, center=None, rng=None):
    """SNN parameters whose shape approximates the polygon P (k <= m edges):
    w_j = n_j / (d_j beta) for the edges (gauge max_j n_j.x / d_j), extra
    neurons copies of random edges scaled by 0.5 (dominated)."""
    c = P.mean(0) if center is None else center
    Q = P - c
    E = np.roll(Q, -1, 0) - Q
    nrm = np.c_[E[:, 1], -E[:, 0]]
    d = (Q * nrm).sum(1)
    W = (nrm / d[:, None]).T / beta                       # (2, k)
    k = W.shape[1]
    if k > m:
        raise ValueError(f"polygon has {k} > m = {m} edges")
    rng = np.random.default_rng(rng)
    extra = W[:, rng.integers(0, k, m - k)] * 0.5
    return np.r_[np.c_[W, extra].ravel(), np.log(beta)]


def merge_vertices(V, dV, tol):
    """Merge consecutive vertices closer than tol (corners of the support
    parametrization); the derivative of a merged vertex is the mean of the
    derivatives of its copies, so that G_merged . dV_merged distributes the
    vertex gradient equally among the copies."""
    groups = [[0]]
    for i in range(1, len(V)):
        if np.linalg.norm(V[i] - V[groups[-1][0]]) <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    if len(groups) > 1 and np.linalg.norm(V[groups[-1][0]] - V[groups[0][0]]) <= tol:
        groups[0] = groups.pop() + groups[0]
    Vm = np.array([V[g].mean(0) for g in groups])
    dVm = np.array([dV[g].mean(0) for g in groups])
    return Vm, dVm


def xy_param(V, dV, solver="fem", tol=1e-9):
    """(x, y) of the polygon and the Jacobian (2, n) via apt.xy_polygon."""
    from apt import xy_polygon
    diam = np.ptp(V, 0).max()
    Vm, dVm = merge_vertices(V, dV, tol * diam)
    if len(Vm) < 3:
        raise ValueError("degenerate polygon")
    c, s = Vm.mean(0), np.ptp(Vm, 0).max()
    y, G = xy_polygon((Vm - c) / s, solver)               # G (2, k, 2)
    return y, np.einsum("akd,kdn->an", G, dVm) / s


def apt_support(p, solver="fem", merge=1e-6):
    """(4 pi A/P^2, 8 pi T/A^2) and its Jacobian (2, N) for the support
    parametrization p in R^N (module level: picklable for worker processes).
    Requires the convexity inequalities convexity_matrix(N) @ p >= 0.
    Vertices closer than merge * diameter are merged (at corners several
    support vertices nearly coincide; pairs ~1e-8 apart are dropped by the
    Delaunay triangulation); effect on T ~ merge, below the FEM accuracy."""
    return xy_param(*support(p), solver=solver, tol=merge)

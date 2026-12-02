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
edges: the same polygons (normals r_i) described by their edge lengths
    l_i >= 0 (edge i has outer normal r_i and direction t_i; l = C p / sin h
    for the support values p). Closure sum l_i t_i = 0 and the scale
    sum l_i = 1 are eliminated: l_E (E = {0, N/3, 2N/3}) are affine in the
    other N - 3 lengths z, and l_E >= 0 gives 3 linear inequalities on z
    (edge_lengths(N)). Translations are not parameters; convexity is the
    bounds z >= 0. Vertices V_k = sum_{i<k} l_i t_i.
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


def edge_lengths(N):
    """Elimination for the edge-length parametrization: l = l0 + L z with
    z in R^{N-3}; returns (l0, L, free, elim). The constraints l_elim >= 0
    read -L[elim] z <= l0[elim]."""
    assert N % 3 == 0, "N must be a multiple of 3 (eliminated normals 120 degrees apart)"
    _, _, t = angles(N)
    elim = np.array([0, N // 3, 2 * N // 3])
    free = np.setdiff1d(np.arange(N), elim)
    K = np.vstack([t.T, np.ones(N)])                  # K l = (0, 0, 1)
    KE_inv = np.linalg.inv(K[:, elim])
    l0, L = np.zeros(N), np.zeros((N, N - 3))
    l0[elim] = KE_inv @ np.array([0.0, 0.0, 1.0])
    L[free, np.arange(N - 3)] = 1.0
    L[elim] = -KE_inv @ K[:, free]
    return l0, L, free, elim


def edges(z):
    z = np.asarray(z, float)
    N = len(z) + 3
    l0, L, _, _ = edge_lengths(N)
    _, _, t = angles(N)
    l = l0 + L @ z
    steps = l[:, None] * t                            # edge vectors
    V = np.vstack([np.zeros(2), np.cumsum(steps[:-1], 0)])
    dsteps = t[:, :, None] * L[:, None, :]            # (N, 2, n)
    dV = np.concatenate([np.zeros((1, 2, N - 3)), np.cumsum(dsteps[:-1], 0)])
    return V, dV


def edges_of_polygon(P, N):
    """Edge lengths (perimeter 1) of the polygon with normals r_i whose
    support values are those of P; returns z (the free lengths)."""
    p = support_of_polygon(P, N)
    l = convexity_matrix(N) @ p / np.sin(2 * np.pi / N)
    l = np.maximum(l, 0.0)
    _, _, free, _ = edge_lengths(N)
    return l[free] / l.sum()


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


def apt_edges(z, solver="fem", merge=1e-6):
    """As apt_support for the edge-length parametrization (z: free lengths;
    requires z >= 0 and the 3 inequalities of edge_lengths).

    Jacobian through the support values of the edges, not through merged
    vertex derivatives: the polygon is the intersection of the half-planes
    x.r_e <= p_e; moving line e changes F by dF/dp_e = alpha_{a,e} + alpha_{b,e}
    over its end vertices a, b, where G_a = alpha_{a,e} r_e + alpha_{a,e'} r_e'
    splits the vertex gradient along the two adjacent normals (exact chain
    rule; edges shorter than merge * diam have dF/dp_e = 0, as at a corner
    the half-plane of a zero-length edge does not change the polygon to first
    order). Then dF/dl = M^+ dF/dp (l = M p, M = C/sin h, translations
    removed) and dF/dz = L^T dF/dl. This is used for y (T and A change to
    second order when a corner is cut); x = 4 pi A/P^2 is differentiated
    exactly in l (dA/dl = p, dP/dl = 1). Correct at corners, where the equal
    split among merged copies of a vertex is not (xy_param)."""
    from apt import xy_polygon
    z = np.asarray(z, float)
    N = len(z) + 3
    l0, L, _, _ = edge_lengths(N)
    _, r, t = angles(N)
    V, _ = edges(z)
    diam = np.ptp(V, 0).max()
    groups = merge_groups(V, merge * diam)
    if len(groups) < 3:
        raise ValueError("degenerate polygon")
    Vm = np.array([V[g].mean(0) for g in groups])
    e_out = np.array([g[-1] for g in groups])          # edge leaving merged vertex a
    c, s = Vm.mean(0), np.ptp(Vm, 0).max()
    F, G = xy_polygon((Vm - c) / s, solver)             # G (2, k, 2), scaled vertices
    G = G / s
    g = np.zeros((2, N))
    for a in range(len(groups)):
        ein, eout = e_out[a - 1], e_out[a]
        B = np.c_[r[ein], r[eout]]                       # G_a = B (alpha_in, alpha_out)
        coef = np.linalg.solve(B, G[:, a, :].T)          # (2, 2): rows in/out, cols F
        g[:, ein] += coef[0]
        g[:, eout] += coef[1]
    M = convexity_matrix(N) / np.sin(2 * np.pi / N)
    S = np.block([[M, r], [r.T, np.zeros((2, 2))]])
    l = l0 + L @ z
    sol = np.linalg.solve(S, np.r_[np.c_[g.T, l], np.zeros((2, 3))])[:N]
    dl = sol[:, :2].T                                    # (2, N)
    # x: the perimeter is not differentiable in p at corners (cutting a corner
    # changes P to first order), but A = l.M^+ l / 2 and P = sum l are smooth in l
    p = sol[:, 2]
    A, P = 0.5 * l @ p, l.sum()
    dl[0] = 4 * np.pi * (p / P**2 - 2 * A / P**3)
    return F, dl @ L


def merge_groups(V, tol):
    """Index groups of consecutive vertices closer than tol (cyclic)."""
    groups = [[0]]
    for i in range(1, len(V)):
        if np.linalg.norm(V[i] - V[groups[-1][0]]) <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    if len(groups) > 1 and np.linalg.norm(V[groups[-1][0]] - V[groups[0][0]]) <= tol:
        groups[0] = groups.pop() + groups[0]
    return groups


# --- roof and floor (bscvt.shapes.RoofFloor): bounds only -------------------

_ROOF = {}


def roof_floor(N):
    """bscvt.shapes.RoofFloor(N), cached per process."""
    if N not in _ROOF:
        from bscvt.shapes import RoofFloor
        _ROOF[N] = RoofFloor(N)
    return _ROOF[N]


def apt_roof(z, solver="fem", merge=1e-6):
    """(4 pi A/P^2, 8 pi T/A^2) and its Jacobian (2, n) for the roof-and-floor
    parametrization z (n = 2N + 1; every point of the box is a convex polygon).

    A and P are exact and smooth in z (bscvt.geometry, RoofFloor.perimeter);
    T and its vertex gradient come from the solver on the polygon with merged
    vertices (closer than merge * diameter: the two vertices at x = 0 or 1
    when a vertical side has length 0). The gradient of a merged vertex is
    split along the normals of its two adjacent edges, G = a n_in + b n_out:
    the first copy (end of the incoming edge) gets a n_in, the last copy
    (start of the outgoing edge) b n_out -- the shape derivative of T is
    carried by the edges, and the zero-length edge between the copies carries
    nothing. (The equal split of fem_torsion is wrong when one copy moves and
    the other does not, e.g. when a vertical side opens.)"""
    from bscvt import geometry
    import fem_torsion
    import lightning_torsion
    z = np.asarray(z, float)
    s = roof_floor((len(z) - 1) // 2)
    V = s.vertices(z)
    A, gA = geometry.area(V[None])
    A, gA = A[0], gA[0]
    P, dP = s.perimeter(z[None])
    P, dP = P[0], dP[0]
    diam = np.ptp(V, 0).max()
    if not A > 1e-6 * diam**2:
        raise ValueError("degenerate (flat) polygon")
    groups = merge_groups(V, merge * diam)
    Vm = np.array([V[g[0]] for g in groups])
    if solver == "fem":
        T, gTm, _ = fem_torsion.torsion(Vm)
    elif solver == "lightning":
        T, gTm, err = lightning_torsion.torsion(Vm, tol=lightning_torsion.TOL)
        if not err <= 1e-4:
            raise RuntimeError(f"lightning: error estimate {err:.1e}")
    else:
        raise ValueError(solver)
    gT = np.zeros_like(V)
    k = len(groups)
    for a, g in enumerate(groups):
        if len(g) == 1:
            gT[g[0]] += gTm[a]
            continue
        din, dout = Vm[a] - Vm[a - 1], Vm[(a + 1) % k] - Vm[a]
        nin = np.array([din[1], -din[0]]) / np.linalg.norm(din)      # outward (ccw)
        nout = np.array([dout[1], -dout[0]]) / np.linalg.norm(dout)
        al, be = np.linalg.solve(np.c_[nin, nout], gTm[a])
        gT[g[0]] += al * nin
        gT[g[-1]] += be * nout
    dA = s.chain(gA[None])[0]
    dT = s.chain(gT[None])[0]
    y = np.array([4 * np.pi * A / P**2, 8 * np.pi * T / A**2])
    J = np.vstack([4 * np.pi * (dA / P**2 - 2 * A / P**3 * dP),
                   8 * np.pi * (dT / A**2 - 2 * T / A**3 * dA)])
    return y, J

"""User code (independent of bscvt): area, perimeter and torsional rigidity of
planar convex polygons, the torsion being computed by the lightning method
(lightning_torsion.py, numpy only, default) or by FreeFEM (torsion.edp).

For a convex body K with area A, perimeter P and torsional rigidity
    T = int_K w,     -Delta w = 1 in K,  w = 0 on the boundary,
the scale-invariant coordinates
    x = 4 pi A / P^2          (isoperimetric inequality: x <= 1)
    y = 8 pi T / A^2          (Saint-Venant inequality:  y <= 1)
both equal 1 for the disk. For convex sets, T P^2 / A^3 = y / (2x) lies in
[1/3, 2/3] (Polya, lower bound, thinning rectangles; Makai, upper bound,
thinning triangles), i.e. 2x/3 <= y <= 4x/3.

Parametrization: K = convex hull of m points in [-1, 1]^2 (as in
examples/user_apw), parameters p in [-1, 1]^(2m). A and P are computed
exactly from the hull vertices; T and its derivatives with respect to the
hull vertices come from
  - lightning_torsion.py (solver="lightning"): rational approximation with
    an a posteriori error bound (accepted below 1e-4; true relative error
    of T 1e-9..1e-6) and Hadamard's formula for the derivative, 10-100 ms;
  - fem_torsion.py (solver="fem"): P1 elements on a quality mesh, 3 midpoint
    refinements, Richardson extrapolation in h (T to ~1e-5, gradient ~1e-4,
    remeshing jumps ~1e-5; 0.01-0.05 s, almost independent of the number of
    vertices);
  - torsion.edp (solver="freefem"): P2 finite elements on a mesh of the
    polygon that moves smoothly with the vertices; the derivative is the
    exact derivative of the discrete T, T to ~1e-5, 0.1-0.3 s.
Points inside the hull have zero derivative.

The computation is done on normalized points (translation and dilation
invariance, see examples/user_adr/adr.py), so the mesh size h is relative
to the size of the polygon.

Requirements for solver="freefem": FreeFEM (https://freefem.org). The
executable is taken from the environment variable FREEFEM, else FreeFem++-nw
or FreeFem++ on the PATH. Each evaluation runs one FreeFEM process.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial import ConvexHull

import fem_torsion
import lightning_torsion

EDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "torsion.edp")
H = 0.05                     # mesh size on the reference polygon (radius 1)


def freefem():
    exe = os.environ.get("FREEFEM") or shutil.which("FreeFem++-nw") or shutil.which("FreeFem++")
    if not exe:
        raise RuntimeError("FreeFEM not found: install it or set FREEFEM=/path/to/FreeFem++")
    return exe


def torsion(V, h=H):
    """T of the convex polygon V (k, 2) (counter-clockwise), its gradient
    (k, 2) with respect to the vertices and the number of triangles."""
    V = np.asarray(V, float)
    with tempfile.TemporaryDirectory(prefix="apt_") as d:
        fin, fout = os.path.join(d, "poly.txt"), os.path.join(d, "out.txt")
        with open(fin, "w") as fh:
            fh.write(f"{len(V)} {float(h):.17g}\n")
            fh.writelines(f"{a:.17g} {b:.17g}\n" for a, b in V)
        r = subprocess.run([freefem(), "-nw", "-ns", "-v", "0", EDP, "-in", fin, "-out", fout],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(fout):
            raise RuntimeError("FreeFEM failed:\n" + (r.stdout + r.stderr)[-2000:])
        lines = open(fout).read().split("\n")
    T, nt = lines[0].split()
    G = np.array([[float(t) for t in ln.split()] for ln in lines[1:] if ln.strip()])
    if G.shape != V.shape:
        raise RuntimeError("unexpected FreeFEM output")
    return float(T), G, int(nt)


def polygon_AP(V):
    """Area and perimeter of the polygon V (k, 2) (counter-clockwise) and
    their gradients (k, 2) with respect to the vertices."""
    Vn, Vp = np.roll(V, -1, 0), np.roll(V, 1, 0)
    A = 0.5 * np.sum(V[:, 0] * Vn[:, 1] - Vn[:, 0] * V[:, 1])
    gA = 0.5 * np.c_[Vn[:, 1] - Vp[:, 1], Vp[:, 0] - Vn[:, 0]]
    d = Vn - V
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    return A, L.sum(), gA, np.roll(u, 1, 0) - u


LIGHTNING_MAX_ERR = 1e-4      # error bound above which an evaluation fails


def xy_polygon(V, solver="lightning", h=H, tol=None):
    """(x, y) = (4 pi A/P^2, 8 pi T/A^2) of the convex polygon V (k, 2)
    (counter-clockwise, size ~1) and the gradients (2, k, 2) with respect to
    its vertices. tol: error bound of the lightning solver (default
    lightning_torsion.TOL)."""
    A, P, gA, gP = polygon_AP(V)
    if A <= 1e-6:
        raise ValueError("degenerate (flat) polygon")
    if solver == "lightning":
        T, gT, err = lightning_torsion.torsion(V, tol=lightning_torsion.TOL if tol is None else tol)
        if not err <= max(LIGHTNING_MAX_ERR, tol or 0):
            raise RuntimeError(f"lightning: error estimate {err:.1e}")
    elif solver == "fem":
        T, gT, _ = fem_torsion.torsion(V)
    elif solver == "freefem":
        T, gT, _ = torsion(V, h)
    else:
        raise ValueError(f"unknown solver {solver!r}")
    y = np.array([4 * np.pi * A / P ** 2, 8 * np.pi * T / A ** 2])
    G = np.stack([4 * np.pi * (gA / P ** 2 - 2 * A / P ** 3 * gP),
                  8 * np.pi * (gT / A ** 2 - 2 * T / A ** 3 * gA)])
    return y, G


def apt(p, solver="lightning", h=H, tol=None):
    """The function handed to the toolbox: (x, y) = (4 pi A/P^2, 8 pi T/A^2)
    and its Jacobian (2, 2m) for the convex hull of the points p.reshape(m, 2).
    solver: "lightning" or "freefem" (h: its mesh size)."""
    P_ = np.asarray(p, float).reshape(-1, 2)
    s = np.ptp(P_, axis=0).max()
    if s <= 1e-12:
        raise ValueError("all points coincide")
    Q = (P_ - P_.mean(0)) / s
    idx = ConvexHull(Q).vertices                 # counter-clockwise
    y, G = xy_polygon(Q[idx], solver, h, tol)
    J = np.zeros((2,) + Q.shape)
    J[:, idx] = G
    return y, J.reshape(2, -1) / s


# ---------------------------------------------------------------------------
# Edge-vector parametrization: p = (v_1, ..., v_n) in [-1, 1]^(2n), closing
# vector v_0 = -sum v_i; the n + 1 vectors sorted by angle, laid end to end,
# form a convex polygon (every parameter is an edge: no inactive parameters,
# no symmetry assumed, box constraints). F is continuous; it is not
# differentiable where two edge vectors are parallel with the same direction
# (the order of the two edges swaps: A and T have a |angle| kink) or an edge
# vector vanishes; P = sum |v_i| is smooth.

def edge_polygon(p, tol=1e-12):
    """Vertices (k, 2), counter-clockwise, of the polygon of the edge vectors
    p.reshape(n, 2) and the closing vector, and C (k, n) with
    dV_k / dv_i = C[k, i] * identity. Zero vectors are dropped."""
    E = np.asarray(p, float).reshape(-1, 2)
    n = len(E)
    E = np.vstack([E, -E.sum(0)])                # index n: the closing vector
    L = np.linalg.norm(E, axis=1)
    idx = np.flatnonzero(L > tol * max(L.max(), 1e-300))
    order = idx[np.argsort(np.arctan2(E[idx, 1], E[idx, 0]), kind="stable")]
    k = len(order)
    V = np.vstack([np.zeros(2), np.cumsum(E[order], axis=0)[:-1]])
    CE = np.zeros((k, n + 1))
    CE[:, order] = np.tril(np.ones((k, k)), -1)  # V_k = sum_{j < k} E[order[j]]
    return V, CE[:, :n] - CE[:, n:]


def apt_edges(p, solver="lightning", h=H, tol=None):
    """(x, y) and the Jacobian (2, 2n) for the edge-vector parametrization."""
    V, C = edge_polygon(p)
    if len(V) < 3:
        raise ValueError("fewer than 3 edges")
    s = np.ptp(V, axis=0).max()
    y, G = xy_polygon((V - V.mean(0)) / s, solver, h, tol)
    J = np.einsum("ki,akd->aid", C, G)           # (2, n, 2)
    return y, J.reshape(2, -1) / s


def edges_from_polygon(V, n, delta=1e-3):
    """Parameters (2n,) whose edge polygon is the convex polygon V (k, 2),
    k <= n + 1, counter-clockwise: the longest edges are split into two
    halves rotated by +-delta (a slight outward bend) until there are n + 1
    edges; the longest edge becomes the closing vector, the others are scaled
    into [-0.9, 0.9]^2."""
    E = list(np.roll(V, -1, 0) - V)
    while len(E) < n + 1:
        i = int(np.argmax([np.hypot(*e) for e in E]))
        e = E.pop(i)
        c, s_ = np.cos(delta), np.sin(delta)
        R = lambda t: np.array([[c, -t * s_], [t * s_, c]])   # noqa: E731
        E[i:i] = [R(-1) @ e / 2, R(1) @ e / 2]
    E = np.array(E)
    if len(E) > n + 1:
        raise ValueError(f"polygon has {len(E)} > n + 1 = {n + 1} edges")
    j = int(np.argmax(np.hypot(E[:, 0], E[:, 1])))
    F = np.delete(E, j, axis=0)
    F = F / np.abs(F).max() * 0.9
    return F.ravel()


# reference values for tests: torsion of a rectangle a x b (single series,
# converges like terms^-4) and of the equilateral triangle of side a
# (sqrt(3) a^4 / 320)
def torsion_rectangle(a, b, terms=2000):
    a, b = max(a, b), min(a, b)
    n = np.arange(1, 2 * terms, 2)
    return float(a * b ** 3 / 12 * (1 - 192 * b / (np.pi ** 5 * a)
                                    * np.sum(np.tanh(n * np.pi * a / (2 * b)) / n ** 5)))

"""User code (independent of bscvt): area, perimeter and torsional rigidity of
planar convex polygons, the torsion being computed by FreeFEM.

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
hull vertices come from torsion.edp (P2 finite elements on a mesh of the
polygon that moves smoothly with the vertices; the derivative is the exact
derivative of the discrete T). Points inside the hull have zero derivative.

The computation is done on normalized points (translation and dilation
invariance, see examples/user_adr/adr.py), so the mesh size h is relative
to the size of the polygon.

Requirements: FreeFEM (https://freefem.org). The executable is taken from
the environment variable FREEFEM, else FreeFem++-nw or FreeFem++ on the PATH.
Each evaluation runs one FreeFEM process (~0.1-0.3 s with the default mesh).
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial import ConvexHull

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


def apt(p, h=H):
    """The function handed to the toolbox: (x, y) = (4 pi A/P^2, 8 pi T/A^2)
    and its Jacobian (2, 2m) for the convex hull of the points p.reshape(m, 2)."""
    P_ = np.asarray(p, float).reshape(-1, 2)
    s = np.ptp(P_, axis=0).max()
    if s <= 1e-12:
        raise ValueError("all points coincide")
    Q = (P_ - P_.mean(0)) / s
    hull = ConvexHull(Q)
    idx = hull.vertices                          # counter-clockwise
    V = Q[idx]
    A, P, gA, gP = polygon_AP(V)
    if A <= 1e-6:
        raise ValueError("degenerate (flat) convex hull")
    T, gT, _ = torsion(V, h)
    x = 4 * np.pi * A / P ** 2
    y = 8 * np.pi * T / A ** 2
    Jx = np.zeros_like(Q)
    Jy = np.zeros_like(Q)
    Jx[idx] = 4 * np.pi * (gA / P ** 2 - 2 * A / P ** 3 * gP)
    Jy[idx] = 8 * np.pi * (gT / A ** 2 - 2 * T / A ** 3 * gA)
    return np.array([x, y]), np.vstack([Jx.ravel(), Jy.ravel()]) / s


# reference values for tests: torsion of a rectangle a x b (series) and of
# the equilateral triangle of side a (sqrt(3) a^4 / 320)
def torsion_rectangle(a, b, terms=2000):
    m = np.arange(1, terms, 2)[:, None]
    n = m.T
    return float((64 * a * b / np.pi ** 6 / (m ** 2 * n ** 2 * (m ** 2 / a ** 2 + n ** 2 / b ** 2))).sum())
